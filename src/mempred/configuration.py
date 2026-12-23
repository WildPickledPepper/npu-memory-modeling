"""Configuration materialization shared by standalone prediction and search."""
import math
import re
from collections import OrderedDict
from dataclasses import replace

from .ir import ModelGraphSpec, OpNode
from .optimizer import UnmodeledConfiguration
from .parallel import validate_parallel
from .frameworks.baselines import ALL_STRATEGIES, STRATEGIES, default_framework, framework_for_plan, get_baseline
from .runtime_spec import ShardingRule
from .static_model import effective_shape_after_tp_ep, group_pp_stage_map


_BOOL = {"reshard_after_forward", "cpu_offload_params", "activation_offload", "gradient_as_bucket_view",
         "cpu_offload_optimizer", "async_reduce_scatter_overlap"}
_EFSDP = "expert_fully_shard_parallel_size"
_SIZES = {"fsdp_size", "micro_batch", "ep_size", "pp_size", "tp_size", "cp_size", _EFSDP}
_PREFETCH = {"fwd_prefetch", "bwd_prefetch"}
_GRAPH_AXES = {"checkpoint", "micro_batch", "loss_tile_tokens", "pp_cuts", "wrap_blocks", "flash_attention",
               "use_fused_rmsnorm"}
_AXES = _BOOL | _SIZES | _PREFETCH | _GRAPH_AXES | {"pp_schedule", "cp_comm_type", "sharding_strategy", "framework"}
_FSDP = {"fsdp1", "fsdp2", "hsdp"}
_INACTIVE_FSDP = dict(reshard_after_forward=True, fwd_prefetch=0, bwd_prefetch=0,
                      async_reduce_scatter_overlap=True, wrap_blocks=1)


def _strategy_shards(strategy, dp):
    """Legal group sizes for an explicitly selected data-parallel strategy."""
    if not isinstance(strategy, str) or strategy not in ALL_STRATEGIES:
        raise ValueError(f"Unknown sharding_strategy: {strategy!r}")
    if strategy == "none":
        return [1] if dp == 1 else []
    if strategy == "hsdp":
        return [d for d in range(2, dp // 2 + 1) if dp % d == 0]
    if dp == 1 and strategy != "fsdp2":
        return []
    return [1 if strategy == "ddp" else dp]


def registered_overlay(plan):
    family = framework_for_plan(plan)
    return any(get_baseline(family, s).overlay == plan.runtime_spec for s in STRATEGIES.get(family, ()))


def candidate_base_plan(base, choice, target):
    """Use the same runtime reset for topology screening and actual materialization."""
    original = framework_for_plan(base)
    switched = original != target
    if not switched and "sharding_strategy" in choice and base.runtime_spec and original in STRATEGIES:
        # A registered overlay is regenerated for the requested strategy. Keep
        # arbitrary user-supplied overlays pinned to their original execution contract.
        if registered_overlay(base):
            base = replace(base, framework_profile="pytorch_2.10_fsdp2", runtime_spec=None,
                           sharding_strategy="hsdp" if base.sharding_strategy == "hsdp" else "fsdp2",
                           gradient_as_bucket_view=None)
    if switched:
        # Never carry the previous runtime overlay, source-derived mesh or per-unit rules into a different family.
        base = replace(base, framework_profile="pytorch_2.10_fsdp2", runtime_spec=None,
                       fsdp_root_unit=None, fsdp_root_reshard_after_forward=None, fsdp_flat_alignment=None, zero_ipg_elements=None,
                       fsdp_mesh_ndim=None, hsdp_defer_replica_sync=None,
                       gradient_as_bucket_view=None, main_grad_dtype=None, unit_reduce_dtypes=None,
                       grad_bucket_elements=None, grad_bucket_alignment=None, overlap_grad_reduce=None,
                       sharding_strategy="hsdp" if base.sharding_strategy == "hsdp" else "fsdp2",
                       cp_comm_type=None, all_gather_dual_buffer=True, wrap_units=None,
                       disable_implicit_prefetch_units=())
    if choice.get("cp_size") == 1 and "cp_comm_type" not in choice:
        base = replace(base, cp_comm_type=None)
    return base


def _check_group_sizes(plan, choice, dp, shard):
    ep = choice.get("ep_size", plan.ep_size)
    if choice.get("framework") == "fsdpturbo":
        # edp_efsdp is built independently of the dense dp_fsdp mesh.
        stage_size = plan.world_size // choice.get("pp_size", plan.pp_size)
        if dp % shard or stage_size % (ep * choice.get(_EFSDP, 1)):
            raise ValueError("Dense shards must divide DP and EP times expert shard count must divide stage size")
    elif dp % shard or dp % ep or (ep > 1 and shard > 1 and shard % ep):
        raise ValueError("DP must divide into whole shard and expert groups; EP must fit within sharded groups")


def _sharding_changes(plan, choice, dp):
    """Derive placement and matching runtime together, before building the ledger."""
    expert_shards = choice.get(_EFSDP, 1)
    ep = choice.get("ep_size", plan.ep_size)
    if expert_shards > 1:
        if choice.get("framework") != "fsdpturbo" or ep == 1:
            raise ValueError(f"{_EFSDP} > 1 requires FSDPTurbo with expert parallelism")
    if choice.get("use_fused_rmsnorm") and choice.get("framework") != "mindspeed":
        raise ValueError("use_fused_rmsnorm requires the MindSpeed branch")
    if "sharding_strategy" not in choice:
        if "framework" in choice:
            raise ValueError("A single framework choice must include sharding_strategy")
        if plan.sharding_strategy not in ("fsdp2", "hsdp"):
            return {}
        shard = choice.get("fsdp_size", math.gcd(dp, plan.fsdp_size))
        changes = dict(fsdp_size=shard, sharding_strategy="fsdp2" if shard == dp else "hsdp")
        if shard != dp and plan.fsdp_mesh_ndim == 1:
            changes["fsdp_mesh_ndim"] = 2
        return changes

    strategy = choice["sharding_strategy"]
    sizes = _strategy_shards(strategy, dp)
    if plan.runtime_spec is not None or plan.framework_profile.startswith("custom"):
        raise ValueError("Cannot switch sharding_strategy with a fixed custom runtime")
    if not sizes or ("fsdp_size" in choice and choice["fsdp_size"] not in sizes):
        raise ValueError(f"Incompatible fsdp_size for sharding_strategy={strategy} and DP={dp}")
    inherited = plan.fsdp_size if plan.sharding_strategy == strategy and plan.fsdp_size in sizes else sizes[-1]
    framework = choice.get("framework", default_framework(strategy))
    changes = get_baseline(framework, strategy).bind(plan)
    changes["fsdp_size"] = choice.get("fsdp_size", inherited)
    if strategy not in _FSDP:
        for key, neutral in _INACTIVE_FSDP.items():
            if key == "async_reduce_scatter_overlap" and framework == "deepspeed":
                continue
            if choice.get(key, neutral) != neutral:
                raise ValueError(f"{key} is inactive for {strategy}")
            if key != "wrap_blocks":
                changes[key] = neutral
    if strategy not in _FSDP | {"zero3"} and choice.get("cpu_offload_params", plan.cpu_offload_params):
        raise ValueError(f"Parameter offload is unsupported for {strategy}")
    if (framework != "deepspeed" and choice.get("cpu_offload_optimizer", plan.cpu_offload_optimizer)
            and not choice.get("cpu_offload_params", plan.cpu_offload_params)):
        raise ValueError(f"Optimizer offload is unsupported for {strategy}")
    if strategy != "ddp" or framework != "pytorch":
        if choice.get("gradient_as_bucket_view") is False:
            raise ValueError("Separate parameter gradient copies require PyTorch DDP")
        changes["gradient_as_bucket_view"] = None
    if strategy != plan.sharding_strategy or strategy not in ("fsdp1", "fsdp2", "hsdp"):
        changes["fsdp_root_unit"] = None
        changes["fsdp_root_reshard_after_forward"] = None
    if strategy != "fsdp1":
        changes["fsdp_flat_alignment"] = None
    if plan.sharding_strategy != strategy:
        changes["zero_ipg_elements"] = None
    if strategy != plan.sharding_strategy or strategy not in ("fsdp2", "hsdp"):
        changes.update(fsdp_mesh_ndim=None, hsdp_defer_replica_sync=None)
    if framework == "fsdpturbo":
        # FSDPTurbo always passes the two-dimensional dp_fsdp mesh, even at 1 x N.
        changes["fsdp_mesh_ndim"] = 2
    return changes


def _turbo_experts(graph, plan, shards):
    """Materialize native FSDPTurbo's separate expert wrappers before simulation."""
    if plan.compute_dtype != "bf16":
        raise ValueError("FSDPTurbo expert wrappers require BF16 compute")
    manifest = graph.manifest
    owners = [p for p in manifest.parameters if not p.tied_to and not p.host_only]
    dense = {p.module_group for p in owners if not p.is_expert}
    experts = [p for p in owners if p.is_expert]
    if not experts:
        raise ValueError("FSDPTurbo EP needs marked expert parameters")
    groups = sorted({p.module_group for p in experts})
    split = {g: g + ".fsdpturbo_experts" for g in groups if g in dense}
    if set(split.values()).intersection(manifest.module_groups()):
        raise ValueError("FSDPTurbo expert group name collision")
    if split:
        params = tuple(replace(p, module_group=split[p.module_group])
                       if p.is_expert and p.module_group in split else p for p in manifest.parameters)
        graph = replace(graph, manifest=replace(manifest, parameters=params))
    units = [split.get(g, g) for g in groups]
    dtypes = dict(plan.unit_reduce_dtypes or {})
    for unit in units:
        if dtypes.setdefault(unit, "fp32") != "fp32":
            raise ValueError(f"Explicit reduction dtype conflicts with FSDPTurbo FP32 for {unit}")
    pattern = "^(?:" + "|".join(map(re.escape, units)) + ")$"
    # Expert placement uses (edp, efsdp, ep), without a second dense TP divisor.
    rule = ShardingRule(pattern, match_field="module_group", tp_size=1, shard_divisor_override=shards)
    spec = replace(plan.runtime_spec, tp_rules=(rule,))
    wraps = plan.wrap_units
    if wraps is not None:
        wraps = tuple(dict.fromkeys((*wraps, *units)))
    stages = plan.pp_stage_groups
    if plan.pp_size > 1 and split:
        mapping = group_pp_stage_map(manifest, plan)
        stages = {i: tuple(g for g, stage in mapping.items() if stage == i) +
                  tuple(new for g, new in split.items() if mapping[g] == i) for i in range(plan.pp_size)}
    plan = replace(plan, runtime_spec=spec, unit_reduce_dtypes=dtypes, wrap_units=wraps, pp_stage_groups=stages)
    # The static ledger chunks dim 0. The native expert wrapper shards dim 1
    # for matrices. Equal-size chunks are byte-equivalent, uneven ones are not.
    for p in graph.manifest.parameters:
        if p.is_expert and not p.tied_to and not p.host_only:
            shape, _ = effective_shape_after_tp_ep(p, plan)
            if any(d % shards for d in shape[:2]):
                raise UnmodeledConfiguration(f"Uneven FSDPTurbo expert sharding for {p.name}")
    return graph, plan


def _positive(name, n):
    if type(n) is not int or n < 1:
        raise ValueError(f"{name} must be a positive integer")
    return n


def _data_parallel(plan):
    return plan.world_size // (plan.tp_size * plan.cp_size * plan.pp_size)


def _checkpointable(block):
    # Do not invent checkpoint boundaries for input embeddings, output heads or loss.
    if block.checkpoint:
        return True
    if block.is_loss_block or not block.inputs or not block.outputs or len(block.ops) < 2:
        return False
    available = set(block.inputs)
    for node in block.ops:
        if node.op in {"embedding", "cross_entropy"} or not available.issuperset(node.inputs):
            return False
        available.update(node.outputs)
    return available.issuperset(block.outputs)


def _check_stages(graph, plan):
    from .engine import _stage_blocks
    if plan.pp_size == 1:
        return
    mapping = group_pp_stage_map(graph.manifest, plan)
    order = []
    for stage in range(plan.pp_size):
        blocks, _ = _stage_blocks(graph, replace(plan, pp_stage=stage))
        if not blocks:
            raise ValueError(f"Empty pipeline stage {stage}")
        for block in blocks:
            for node in block.ops:
                for name in node.params:
                    owner = graph.manifest.resolve_owner_param(name)
                    if mapping.get(owner.module_group) != stage:
                        raise ValueError(f"Cross-stage parameter {name} needs an explicit placement model")
        order.extend(blocks)
    if tuple(order) != graph.blocks:
        raise ValueError("Pipeline stages must be contiguous in graph order")


def _tile_loss(graph, tile):
    """Only replace a private, bias-free output projection and its sole CE consumer."""
    if graph.blocks and len(graph.blocks[-1].ops) == 1:
        loss = graph.blocks[-1]
        ce = loss.ops[0]
        if ce.op == "chunked_cross_entropy":
            if ce.attrs.get("tile_schedule"):
                raise ValueError("Apply token tiling to the original graph, not a materialized vocabulary schedule")
            node = replace(ce, attrs={**ce.attrs, "tile_tokens": tile})
            return replace(graph, blocks=graph.blocks[:-1] + (replace(loss, ops=(node,)),))
    if len(graph.blocks) < 2:
        raise ValueError("Chunked CE needs an output projection")
    head, loss = graph.blocks[-2:]
    if len(head.ops) != 1 or len(loss.ops) != 1 or head.checkpoint or loss.checkpoint:
        raise ValueError("Chunked CE needs separate non-checkpointed projection and loss blocks")
    proj, ce = head.ops[0], loss.ops[0]
    if (proj.op != "linear" or len(proj.params) != 1 or len(proj.inputs) != 1 or proj.attrs
            or ce.op != "cross_entropy" or not loss.is_loss_block or len(ce.inputs) != 2
            or proj.outputs != (ce.inputs[0],) or ce.attrs.get("upcast_dtype", "fp32") != "fp32"
            or set(ce.attrs) - {"upcast_dtype", "release_logits_before_backward", "vocab_parallel"}):
        raise ValueError("Chunked CE requires a bias-free head and plain FP32 cross entropy")
    node = OpNode(ce.id, "chunked_cross_entropy", (proj.inputs[0], ce.inputs[1]), ce.outputs,
                  params=proj.params, attrs={"tile_tokens": tile, "dual_dw_buffer": True}, phase=ce.phase)
    merged = replace(loss, inputs=node.inputs, ops=(node,), wrap_unit=head.wrap_unit)
    return replace(graph, blocks=graph.blocks[:-2] + (merged,))


def _fuse_rmsnorm(graph):
    """Select the existing single-op RMSNorm path with FP32 inverse RMS."""
    changed = False
    blocks = []
    for block in graph.blocks:
        ops = []
        for node in block.ops:
            if (node.op == "rmsnorm" and node.attrs.get("upcast_dtype") == "fp32"
                    and len(node.params) == len(node.inputs) == len(node.outputs) == 1):
                node = replace(node, attrs={k: v for k, v in node.attrs.items() if k != "upcast_dtype"})
                changed = True
            ops.append(node)
        blocks.append(replace(block, ops=tuple(ops)))
    if not changed:
        raise ValueError("No compatible unfused RMSNorm with FP32 upcast")
    return replace(graph, blocks=tuple(blocks))


def _fuse_attention(graph):
    """Recognize only a private QK^T -> softmax -> cast -> PV chain."""
    from collections import Counter
    uses = Counter(x for b in graph.blocks for n in b.ops for x in n.inputs)
    exported = {x for b in graph.blocks for x in b.outputs}
    changed = False
    blocks = []
    for block in graph.blocks:
        ops = []
        for node in block.ops:
            ops.append(node)
            scaled = (len(ops) >= 5 and ops[-4].op == "scalar_pointwise"
                      and ops[-4].attrs == {"attention_scale": True})
            span = 5 if scaled else 4
            chain = ops[-span:]
            if scaled:
                if chain[1].inputs != chain[0].outputs:
                    continue
                chain = [chain[0], *chain[2:]]
            if [n.op for n in chain] != ["matmul", "softmax", "cast", "matmul"]:
                continue
            qk, soft, cast, pv = chain
            if (qk.attrs != {"transpose_b": True} or len(qk.inputs) != 2 or len(pv.inputs) != 2
                    or soft.attrs != {"upcast_dtype": "fp32"} or cast.attrs != {"dtype": "compute"}
                    or pv.attrs or any(n.params or n.buffers or n.release_inputs_after_forward for n in ops[-span:])
                    or any(len(n.outputs) != 1 or uses[n.outputs[0]] != 1 or n.outputs[0] in exported
                           for n in ops[-span:-1])
                    or soft.inputs != ops[-4].outputs or cast.inputs != soft.outputs or pv.inputs[:1] != cast.outputs):
                continue
            ops[-span:] = [replace(pv, op="flash_attention", inputs=(*qk.inputs, pv.inputs[1]))]
            changed = True
        blocks.append(replace(block, ops=tuple(ops)))
    if not changed:
        raise ValueError("No compatible private attention chain")
    return replace(graph, blocks=tuple(blocks))


def _wrap(graph, width):
    # Merge whole, adjacent, independent parameter groups into a single executable block.
    # Keep checkpoint boundaries intact by declining incompatible combinations.
    groups = graph.manifest.module_groups()
    owners = {}
    blocks = []
    pending = []

    def flush():
        if len(pending) < 2:
            blocks.extend(pending)
        else:
            first = pending[0]
            for block in pending:
                owners[block.wrap_unit] = first.wrap_unit
            blocks.append(replace(first, ops=tuple(n for b in pending for n in b.ops),
                                  outputs=pending[-1].outputs))
        pending.clear()

    for block in graph.blocks:
        if (not _checkpointable(block) or not block.wrap_unit or block.wrap_unit not in groups
                or block.checkpoint or len(block.inputs) != 1 or len(block.outputs) != 1
                or any(graph.manifest.resolve_owner_param(p).module_group != block.wrap_unit
                       for n in block.ops for p in n.params)):
            flush()
            blocks.append(block)
            continue
        if pending and pending[-1].outputs != block.inputs:
            flush()
        pending.append(block)
        if len(pending) == width:
            flush()
    flush()
    if not owners or any(sum(b.wrap_unit == k for b in graph.blocks) != 1 for k in owners):
        raise ValueError("Wrapping needs consecutive uncheckpointed single-use groups")
    def remap(items):
        return tuple(replace(p, module_group=owners.get(p.module_group, p.module_group)) for p in items)
    manifest = replace(graph.manifest, parameters=remap(graph.manifest.parameters),
                       buffers=remap(graph.manifest.buffers))
    return replace(graph, manifest=manifest, blocks=tuple(blocks))


def _scale(raw, graph, micro, tp, cp):
    dims = {**graph.dims, "B": micro}
    for key, value in (("TP", tp), ("CP", cp)):
        if key in dims:
            dims[key] = value
    if dims == graph.dims:
        return graph
    scaled = ModelGraphSpec.from_dict({**raw, "dims": dims})
    if scaled.manifest != graph.manifest:
        raise ValueError("Batch or parallel change would alter model parameters or buffers")
    return scaled


def prepare_configuration(model_graph, plan, choice, global_batch=None, *, cache=None):
    """Prepare one training configuration for prediction, preserving the global graph."""
    raw = model_graph if isinstance(model_graph, dict) else model_graph.to_dict()
    cache = {} if cache is None else cache
    if "original" not in cache:
        cache["original"] = ModelGraphSpec.from_dict(raw)
    graph = cache["original"]
    batch = graph.dims.get("B", graph.inputs[0].shape[0] if graph.inputs and graph.inputs[0].shape else 1)
    total = batch * _data_parallel(plan) * plan.grad_accum_steps if global_batch is None else global_batch
    _positive("global_batch", total)
    if not isinstance(choice, dict) or set(choice) - _AXES:
        raise ValueError("Only tunable configuration fields may be changed")
    choice = dict(choice)
    if ("sharding_strategy" not in choice and plan.sharding_strategy not in ("fsdp2", "hsdp")
            and set(choice) & {"fsdp_size", "reshard_after_forward", *_PREFETCH}):
        raise ValueError("Sharding and prefetch axes require an FSDP2/HSDP plan")
    if "pp_cuts" in choice and choice["pp_cuts"] not in ("auto", "earlier", "later") and (not isinstance(choice["pp_cuts"], (tuple, list))
                               or any(type(i) is not int for i in choice["pp_cuts"])):
        raise ValueError("pp_cuts must contain integer offsets")
    if plan.pp_stage_groups is not None and ("pp_size" in choice or "pp_cuts" in choice):
        raise ValueError("Changing pp_size requires automatic stage placement")
    if "ep_size" in choice and choice["ep_size"] != 1 and not any(
            n.op == "ep_all_to_all" for b in graph.blocks for n in b.ops):
        raise ValueError("EP requires explicit routing boundaries")
    for name, value in choice.items():
        if name in _SIZES or name == "wrap_blocks":
            _positive(name, value)
        if name in _PREFETCH | {"loss_tile_tokens"} and (type(value) is not int or value < 0):
            raise ValueError(f"{name} requires a nonnegative integer")
        if name in _BOOL | {"flash_attention", "use_fused_rmsnorm"} and type(value) is not bool:
            raise ValueError(f"{name} requires a boolean")
    if "checkpoint" in choice:
        choice["checkpoint"] = checkpoint_names(graph, choice["checkpoint"])
    micro = choice.get("micro_batch", batch)
    if micro != batch and not any(t["shape"] and t["shape"][0] == "B" for t in raw.get("inputs", ())):
        raise ValueError("Changing micro_batch requires symbolic B")
    pp = choice.get("pp_size", plan.pp_size)
    model_parallel = choice.get("tp_size", plan.tp_size) * choice.get("cp_size", plan.cp_size) * pp
    if plan.world_size % model_parallel:
        raise ValueError("Model parallel size must divide card count")
    dp = plan.world_size // model_parallel
    accum, rem = divmod(total, dp * micro)
    if rem or not accum:
        raise ValueError("Global batch must be divisible by DP size times micro_batch")
    sharding = _sharding_changes(plan, choice, dp)
    shard = sharding.get("fsdp_size", plan.fsdp_size)
    _check_group_sizes(plan, choice, dp, shard)
    key = (micro, choice.get("tp_size", plan.tp_size) if "TP" in graph.dims else 1,
           choice.get("cp_size", plan.cp_size) if "CP" in graph.dims else 1)
    if key not in cache:
        cache[key] = _scale(raw, graph, *key)
    graph = cache[key]
    changes = {k: v for k, v in choice.items() if k not in _GRAPH_AXES and k not in ("framework", _EFSDP)}
    changes.update(sharding)
    schedule = "none" if pp == 1 else ("1f1b" if plan.pp_schedule == "none" else plan.pp_schedule)
    schedule = changes.pop("pp_schedule", schedule)
    if (pp == 1) != (schedule == "none"):
        raise ValueError("Pipeline schedule must match pp_size")
    stride = changes.get("tp_size", plan.tp_size) * changes.get("cp_size", plan.cp_size)
    current = replace(plan, **changes, pp_schedule=schedule, pp_stage=plan.rank // stride % pp,
                      grad_accum_steps=accum)
    if (current.framework_profile == "pytorch_2.10_fsdp2" and current.cpu_offload_optimizer
            and not current.cpu_offload_params):
        raise ValueError("PyTorch FSDP2 CPUOffloadPolicy also requires parameter offload")
    # Keep a bounded set of immutable graph prefixes for this workload.
    # Runtime-only changes still rebuild the plan, ledger and event lifetimes.
    variants = cache.setdefault("variants", OrderedDict())
    prefix = key

    def transform(name, value, apply):
        nonlocal graph, prefix
        prefix = (prefix, name, value)
        if prefix not in variants:
            variants[prefix] = apply(graph)
            if len(variants) > 16:
                variants.popitem(last=False)
        variants.move_to_end(prefix)
        graph = variants[prefix]

    if "checkpoint" in choice:
        names = set(choice["checkpoint"])
        transform("checkpoint", choice["checkpoint"], lambda g: replace(g, blocks=tuple(
            replace(b, checkpoint=b.name in names) if b.checkpoint != (b.name in names) else b
            for b in g.blocks)))
    if current.activation_offload and not any(b.checkpoint for b in graph.blocks):
        raise ValueError("Activation offload requires checkpointed blocks")
    if choice.get("flash_attention"):
        transform("flash_attention", True, _fuse_attention)
    if choice.get("use_fused_rmsnorm"):
        transform("use_fused_rmsnorm", True, _fuse_rmsnorm)
    if choice.get("loss_tile_tokens"):
        tile = choice["loss_tile_tokens"]
        transform("loss_tile_tokens", tile, lambda g: _tile_loss(g, tile))
    if choice.get("wrap_blocks", 1) > 1:
        if current.wrap_units or current.pp_stage_groups or current.trainable_scope != "full":
            raise ValueError("Wrapping conflicts with fixed placement or fine-tuning")
        width = choice["wrap_blocks"]
        transform("wrap_blocks", width, lambda g: _wrap(g, width))
    cuts = choice.get("pp_cuts", "auto")
    if cuts != "auto":
        groups = graph.manifest.module_groups()
        if cuts in ("earlier", "later"):
            if pp == 1:
                raise ValueError("Relative stage cuts require multiple pipeline stages")
            width, extra = divmod(len(groups), pp)
            shift = -1 if cuts == "earlier" else 1
            cuts = [i * width + min(i, extra) + shift for i in range(1, pp)]
        bounds = (0, *cuts, len(groups))
        if len(bounds) != pp + 1 or any(a >= b for a, b in zip(bounds, bounds[1:])):
            raise ValueError("Provide pp_size - 1 increasing interior stage cuts")
        current = replace(current, pp_stage_groups={
            i: tuple(groups[a:b]) for i, (a, b) in enumerate(zip(bounds, bounds[1:]))})
    if choice.get("framework") == "fsdpturbo" and current.ep_size > 1:
        graph, current = _turbo_experts(graph, current, choice.get(_EFSDP, 1))
    validate_parallel(graph, current)
    _check_stages(graph, current)
    return graph, current



def checkpoint_names(graph, value):
    eligible = tuple(b.name for b in graph.blocks if _checkpointable(b))
    if type(value) is int and 0 <= value <= len(eligible):
        return eligible[:value]
    if isinstance(value, (list, tuple)) and all(isinstance(n, str) and n in eligible for n in value):
        return tuple(name for name in eligible if name in value)
    if value in ("original", "all", "none"):
        return {"original": tuple(b.name for b in graph.blocks if b.checkpoint),
                "all": eligible, "none": ()}[value]
    raise ValueError("checkpoint requires original, all, none, count or eligible block names")
