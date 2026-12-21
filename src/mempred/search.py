"""Peak-guided search over counterfactual training configurations."""
from __future__ import annotations

import math
from dataclasses import replace

from .config import TrainingPlan
from .engine import _simulate
from .configuration import (_AXES, _BOOL, _SIZES, _PREFETCH, _FSDP, _INACTIVE_FSDP,
                            _sharding_changes, _strategy_shards,
                            _data_parallel, _positive, checkpoint_names, prepare_configuration)
from .ir import ModelGraphSpec
from .optimizer import DeferredPeak, InvalidConfiguration, UnmodeledConfiguration, optimize_configurations
from .parallel import cp_policy
from .frameworks.baselines import (ALL_STRATEGIES, STRATEGIES, VERSIONS, default_framework,
                                   describe_baselines, framework_for_plan, get_baseline)
from .static_model import compute_static_ledger


def _divisors(n):
    small = [d for d in range(1, math.isqrt(n) + 1) if n % d == 0]
    return small + [n // d for d in reversed(small) if d * d != n]


def _plan_dict(plan):
    return {k: v for k, v in plan.to_dict().items() if k in TrainingPlan.__dataclass_fields__}


def _automatic_space(graph, plan, total, symbolic, allow_offload, strategies, frameworks):
    """Discover transformations from graph operations, never from model names."""
    from .configuration import _fuse_attention, _tile_loss
    from .parallel import _attention_sites, sequence_length

    nodes = [n for block in graph.blocks for n in block.ops]
    divisors = _divisors(plan.world_size)
    space = {}
    eligible = checkpoint_names(graph, "all")
    if eligible:
        space["checkpoint"] = ["original", "none", len(eligible) // 2, "all"]
        if allow_offload or plan.activation_offload:
            space["activation_offload"] = [False, True]
    if strategies:
        space["sharding_strategy"] = strategies
        space["framework"] = frameworks
        if "pytorch" in frameworks and "ddp" in strategies:
            space["gradient_as_bucket_view"] = [True, False]
        if "deepspeed" in frameworks and (allow_offload or plan.cpu_offload_optimizer):
            space["cpu_offload_optimizer"] = [False, True]
        if "mindspeed" in frameworks and any(
                n.op == "rmsnorm" and n.attrs.get("upcast_dtype") == "fp32" for n in nodes):
            space["use_fused_rmsnorm"] = [False, True]
    fsdp = bool(_FSDP.intersection(strategies)) if strategies else plan.sharding_strategy in ("fsdp2", "hsdp")
    if fsdp:
        space.update(fsdp_size=divisors, reshard_after_forward=[True, False],
                     fwd_prefetch=[plan.fwd_prefetch, 0, 1], bwd_prefetch=[plan.effective_bwd_prefetch, 0, 1],
                     async_reduce_scatter_overlap=[True, False])
        if len(eligible) > 1 and not plan.wrap_units and not plan.pp_stage_groups and plan.trainable_scope == "full":
            space["wrap_blocks"] = [1, 2]
    if (allow_offload or plan.cpu_offload_params) and (fsdp or "zero3" in strategies or plan.cpu_offload_params):
        space["cpu_offload_params"] = [False, True]
    if symbolic:
        space["micro_batch"] = _divisors(total)
    if any(p.tp_axis for p in graph.manifest.parameters):
        heads = [graph.dims.get(k, 0) for k in ("NH", "KV_H", "num_attention_heads", "num_key_value_heads")]
        space["tp_size"] = [
            d for d in divisors if all(h % d == 0 for h in heads)
            and all(p.shape[(1 if p.is_expert else 0) if p.tp_axis == "col" else -1] % d == 0
                    for p in graph.manifest.parameters if p.tp_axis)]
    seq = sequence_length(graph)
    if seq and _attention_sites(nodes):
        space["cp_size"] = [d for d in divisors if seq % d == 0]
    if any(p.is_expert for p in graph.manifest.parameters) and any(n.op == "ep_all_to_all" for n in nodes):
        space["ep_size"] = [d for d in divisors if all(p.shape[0] % d == 0 for p in graph.manifest.parameters if p.is_expert)]
    groups = graph.manifest.module_groups()
    if not plan.pp_stage_groups and len(groups) > 1 and not any(p.tied_to for p in graph.manifest.parameters):
        space["pp_size"] = [d for d in divisors if d <= len(groups)]
        if len(space["pp_size"]) > 1:
            space["pp_schedule"] = ["none", "1f1b", "fill_drain"]
            # Use relative cuts so edits to wrapping or stage count do not
            # silently reuse cuts from a different topology.
            space["pp_cuts"] = ["auto", "earlier", "later"]
    try:
        _fuse_attention(graph)
    except ValueError:
        pass
    else:
        space["flash_attention"] = [False, True]
    try:
        _tile_loss(graph, 128)
    except ValueError:
        pass
    else:
        space["loss_tile_tokens"] = [0, 128, 64]
    return space


def _fit_strategy(candidate, axes, dp):
    """Link a strategy edit to its dependent axes without leaving the declared space."""
    strategy = candidate["sharding_strategy"]
    framework = candidate.get("framework", default_framework(strategy))
    if strategy not in STRATEGIES[framework]:
        return False
    sizes = _strategy_shards(strategy, dp)
    if "fsdp_size" in axes:
        sizes = [s for s in sizes if s in axes["fsdp_size"]]
    if not sizes:
        return False
    if "fsdp_size" in axes and candidate["fsdp_size"] not in sizes:
        candidate["fsdp_size"] = sizes[-1]
    if strategy not in _FSDP:
        candidate.update({k: v for k, v in _INACTIVE_FSDP.items() if k in axes})
    if strategy not in _FSDP | {"zero3"} and "cpu_offload_params" in axes:
        candidate["cpu_offload_params"] = False
    if framework != "deepspeed" and "cpu_offload_optimizer" in axes:
        candidate["cpu_offload_optimizer"] = False
    if "gradient_as_bucket_view" in axes and (framework, strategy) != ("pytorch", "ddp"):
        candidate["gradient_as_bucket_view"] = True
    if "use_fused_rmsnorm" in axes and framework != "mindspeed":
        candidate["use_fused_rmsnorm"] = False
    return all(v in axes[k] for k, v in candidate.items())


def _edits(axes, choice):
    for framework in axes.get("framework", (None,)):
        strategies = axes.get("sharding_strategy", ())
        for strategy in STRATEGIES[framework] if framework else strategies:
            if strategy not in strategies:
                continue
            edit = dict(sharding_strategy=strategy)
            if framework:
                edit["framework"] = framework
            yield "framework" if framework != choice.get("framework") else "sharding_strategy", edit
    for key in ("tp_size", "cp_size", "pp_size", "ep_size", "micro_batch"):
        for value in axes.get(key, ()):
            if value != choice[key]:
                yield key, {key: value}


def _linked_neighbors(axes, keys, choice, plan, total):
    """Seed compatible topology changes that cannot be reached by one legal edit."""
    for axis, edit in _edits(axes, choice):
        candidate = {**choice, **edit}
        width = math.prod(candidate.get(k, getattr(plan, k)) for k in ("tp_size", "cp_size", "pp_size"))
        if plan.world_size % width:
            continue
        dp = plan.world_size // width
        if total % dp:
            continue
        if "sharding_strategy" in axes:
            if not _fit_strategy(candidate, axes, dp):
                continue
        elif "fsdp_size" in axes:
            compatible = [v for v in axes["fsdp_size"] if dp % v == 0]
            if not compatible:
                continue
            candidate["fsdp_size"] = max(compatible)
        if "pp_schedule" in axes and axis == "pp_size":
            candidate["pp_schedule"] = "none" if candidate["pp_size"] == 1 else "1f1b"
        if "micro_batch" in axes and (total // dp) % candidate["micro_batch"]:
            candidate["micro_batch"] = 1
        if "ep_size" in axes and dp % candidate["ep_size"]:
            continue
        if candidate != choice and all(v in axes[k] for k, v in candidate.items()):
            yield axis, tuple(axes[k].index(candidate[k]) for k in keys)


def _axes(graph, plan, space, batch, total, symbolic, strategies, frameworks):
    dp = _data_parallel(plan)
    original = tuple(b.name for b in graph.blocks if b.checkpoint)
    fsdp = plan.sharding_strategy in ("fsdp2", "hsdp")
    if space is None:
        space = {"checkpoint": ["original", "all", "none"]}
        if strategies:
            space["sharding_strategy"] = strategies
            space["framework"] = frameworks
        if (_FSDP.intersection(strategies) if strategies else fsdp):
            space.update(fsdp_size=_divisors(dp), reshard_after_forward=[True, False],
                         bwd_prefetch=[0, plan.effective_bwd_prefetch], fwd_prefetch=[0, plan.fwd_prefetch])
        if symbolic:
            space["micro_batch"] = _divisors(total // dp)
    if not isinstance(space, dict) or set(space) - _AXES:
        raise ValueError(f"Search space must be a mapping of these axes: {sorted(_AXES)}")
    if "framework" in space:
        names = space["framework"]
        if not isinstance(names, list) or not names or any(not isinstance(f, str) or f not in STRATEGIES for f in names):
            raise ValueError(f"framework requires a nonempty list from {list(STRATEGIES)}")
        if "sharding_strategy" not in space:
            space = {**space, "sharding_strategy": [s for f in names for s in STRATEGIES[f]]}
    if "sharding_strategy" not in space and not fsdp and set(space) & {"fsdp_size", "reshard_after_forward", *_PREFETCH}:
        raise ValueError("Sharding and prefetch axes require an FSDP2/HSDP plan")
    if ("pp_size" in space or "pp_cuts" in space) and plan.pp_stage_groups is not None:
        raise ValueError("Changing pp_size requires automatic stage placement")
    if "ep_size" in space and (not any(p.is_expert for p in graph.manifest.parameters)
                               or not any(n.op == "ep_all_to_all" for b in graph.blocks for n in b.ops)):
        raise ValueError("ep_size requires expert parameters and explicit ep_all_to_all operators")
    axes = {}
    for key in sorted(space):
        values = space[key]
        if not isinstance(values, list) or not values:
            raise ValueError(f"{key} requires a non-empty list")
        normalized = []
        for v in values:
            if key == "sharding_strategy" and (not isinstance(v, str) or v not in ALL_STRATEGIES):
                raise ValueError(f"Unknown sharding_strategy: {v!r}")
            if (key in _BOOL or key in ("flash_attention", "use_fused_rmsnorm")) and type(v) is not bool:
                raise ValueError(f"{key} requires booleans")
            if key in _SIZES:
                _positive(key, v)
            if key in _PREFETCH and (type(v) is not int or v < 0):
                raise ValueError(f"{key} requires non-negative integers")
            if key == "micro_batch" and v != batch and not symbolic:
                raise ValueError("Changing micro_batch requires symbolic B in the original graph inputs")
            if key == "loss_tile_tokens" and (type(v) is not int or v < 0):
                raise ValueError("loss_tile_tokens requires zero (original) or positive tile sizes")
            if key == "cp_comm_type" and (not isinstance(v, str) or not v.strip()):
                raise ValueError("cp_comm_type requires nonempty strings")
            if key == "pp_schedule" and v not in ("none", "1f1b", "fill_drain"):
                raise ValueError("Invalid pipeline schedule")
            if key == "pp_cuts" and v not in ("auto", "earlier", "later"):
                if not isinstance(v, list) or any(type(x) is not int for x in v):
                    raise ValueError("pp_cuts requires lists of module group offsets")
                v = tuple(v)
            if key == "wrap_blocks":
                _positive(key, v)
            if key == "checkpoint":
                v = checkpoint_names(graph, v)
            if v not in normalized:
                normalized.append(v)
        initial = {"flash_attention": False, "loss_tile_tokens": 0, "pp_cuts": "auto", "wrap_blocks": 1, "checkpoint": original, "micro_batch": batch, "bwd_prefetch": plan.effective_bwd_prefetch}
        initial["framework"] = framework_for_plan(plan)
        initial["use_fused_rmsnorm"] = False
        preferred = initial[key] if key in initial else getattr(plan, key)
        axes[key] = sorted(normalized, key=lambda v: v != preferred)
    return axes


def _placements(graph, plan):
    """Compute per-rank bounds from storage still live after the first optimizer step."""
    placements = {}
    ranks = []
    stride = plan.tp_size * plan.cp_size
    for rank in range(plan.world_size):
        stage = rank // stride % plan.pp_size
        position = stage, rank // (stride * plan.pp_size) % plan.fsdp_size
        if position not in placements:
            local = replace(plan, rank=rank, pp_stage=stage)
            ledger = compute_static_ledger(graph.manifest, local)
            # OptimizerRuntime.step emits Y3 once and marks it resident. Every
            # search simulates at least two complete training updates.
            bound = ledger.resident_steady_bytes
            host = ledger.cpu_resident_bytes
            if local.cpu_offload_params:
                # emit_init skips parameter storage on this path.
                bound = ledger.y4_grad_buffer + ledger.y5_model_buffer + ledger.y6_other_buffer
                host += ledger.model_state_capacity_bytes["gradient"]
            key = (stage, tuple((e.name, e.nbytes, e.device) for e in ledger.entries),
                   tuple((name, tuple(group.items())) for name, group in ledger.group_bytes.items()))
            placements[position] = (key, bound, host)
        ranks.append(placements[position])
    return ranks


def _cost(result, plan):
    # Count actual simulated operations in one update. No latency coefficients.
    steady = [e for e in result.event_table if e["step"] == plan.num_steps]
    communication = ("fsdp.all_gather.", "fsdp.prefetch.", "fsdp.reduce_scatter.", "hsdp.all_reduce",
                     "dp.all_reduce.", "fsdp1.reduce_scatter.", "fsdp1.d2h_grad_shard.",
                     "h2d.staging.", "fsdp.d2h", "act_offload.d2h.", "act_offload.h2d", "ep.all_to_all", "pp.send", "pp.recv", "tp.all_reduce", "tp.all_gather", "cp.")
    return {
        "communication_events": sum(e["op"].removeprefix("recompute.").startswith(communication)
                                    for e in steady),
        "recompute_events": sum(e["op"].startswith("recompute.") for e in steady),
        "activation_host_bytes": sum(e.get("offloaded_bytes", 0) for e in steady),
    }


def _evaluate(graph, plan, framework_factory, placements):
    cache = {}
    peaks = []
    unknown = {}
    stride = plan.tp_size * plan.cp_size
    for rank, (signature, bound, _) in enumerate(placements):
        stage = (rank // stride) % plan.pp_size
        key = rank if framework_factory else signature
        local = replace(plan, rank=rank, pp_stage=stage)
        if key not in cache:
            spec = framework_factory(graph, local) if framework_factory else None
            if framework_factory and spec is None:
                raise ValueError("Framework factory returned no program")
            result = _simulate(graph, local, framework_spec=spec)
            peak = max(result.event_table, key=lambda row: row["peak_bytes"])
            cache[key] = {
                **_cost(result, local), "rank": rank, "stage": stage, "peak_bytes": peak["peak_bytes"],
                "cold_bytes": result.cold_peak["peak_bytes"], "steady_bytes": result.steady_peak["peak_bytes"],
                "cpu_resident_bytes": result.static_ledger.cpu_resident_bytes,
                "trigger": {k: peak[k] for k in ("step", "event_id", "phase", "module", "op", "by_category_bytes")},
            }
            unknown.update(dict.fromkeys(result.unknown_items))
        if cache[key]["peak_bytes"] < bound:
            raise AssertionError("Resident bound exceeds simulated peak")
        peaks.append(cache[key])
    worst = max(peaks, key=lambda p: p["peak_bytes"])
    return {
        "peak_bytes": worst["peak_bytes"], "worst_rank": worst["rank"], "trigger": worst["trigger"],
        "cold_bytes": max(p["cold_bytes"] for p in peaks), "steady_bytes": max(p["steady_bytes"] for p in peaks),
        "cpu_resident_bytes_per_rank_max": max(p["cpu_resident_bytes"] for p in peaks),
        "rank_peaks_bytes": [p["peak_bytes"] for p in peaks], "rank_sweeps": len(cache),
        "host_budget_used_bytes": sum(pos[2] + p["activation_host_bytes"] for pos, p in zip(placements, peaks)),
        "cost_proxy": {k: max(p[k] for p in peaks) for k in ("communication_events", "recompute_events")},
        "unknown_items": list(unknown),
    }


def _topology_check(choice, plan, total, batch):
    """Cheap necessary conditions only. The predictor still validates every survivor."""
    pp = choice.get("pp_size", plan.pp_size)
    width = pp * choice.get("tp_size", plan.tp_size) * choice.get("cp_size", plan.cp_size)
    dp, remainder = divmod(plan.world_size, width)
    if remainder:
        return "Model parallel size must divide card count"
    if total % (dp * choice.get("micro_batch", batch)):
        return "Global batch must be divisible by DP size times micro_batch"
    try:
        shard = _sharding_changes(plan, choice, dp).get("fsdp_size", plan.fsdp_size)
    except ValueError as exc:
        return str(exc)
    ep = choice.get("ep_size", plan.ep_size)
    if dp % shard or dp % ep or (ep > 1 and shard > 1 and shard % ep):
        return "DP must divide into whole shard and expert groups; EP must fit within sharded groups"
    if "pp_schedule" in choice and (pp == 1) != (choice["pp_schedule"] == "none"):
        return "Pipeline schedule must match pp_size"
    if pp == 1 and choice.get("pp_cuts") in ("earlier", "later"):
        return "Relative stage cuts require multiple pipeline stages"
    if choice.get("activation_offload", plan.activation_offload) and choice.get("checkpoint") == ():
        return "Activation offload requires checkpointed blocks"
    return True


def _priority(row, key, old, new, *, layers=None):
    """Use bytes exposed to a change for scheduling only. Never prune on this estimate."""
    cats = row["trigger"]["by_category_bytes"]
    state = ("weight", "master", "moment", "grad_shard", "grad_buffer", "optimizer_temp",
             "gradient", "full_grad")
    active = ("activation", "checkpoint", "input", "workspace", "logits", "loss_buf")
    gathered = ("comm_buffer", "gathered_weight", "staging")
    targets = {
        "checkpoint": ("activation",),
        "loss_tile_tokens": ("logits", "loss_buf"),
        "flash_attention": ("activation", "workspace"),
        "use_fused_rmsnorm": ("activation", "workspace"),
        "cp_size": active,
        "cp_comm_type": active + gathered,
        "tp_size": state + active + gathered,
        "async_reduce_scatter_overlap": ("comm_buffer", "gradient", "full_grad"),
        "cpu_offload_optimizer": ("master", "moment", "optimizer_temp"),
        "pp_schedule": active,
        "pp_cuts": active + state,
        "wrap_blocks": gathered,
        "activation_offload": ("checkpoint",),
        "cpu_offload_params": state,
        "micro_batch": active,
        "sharding_strategy": state + gathered,
        "framework": state + gathered,
        "gradient_as_bucket_view": ("gradient", "grad_buffer", "full_grad"),
        "fsdp_size": state,
        "pp_size": state + active,
        "ep_size": state + gathered,
        "reshard_after_forward": gathered,
        "fwd_prefetch": gathered,
        "bwd_prefetch": gathered,
    }
    if key == "checkpoint":
        direction = len(new) > len(old)
    elif key == "loss_tile_tokens":
        direction = new > 0 and (old == 0 or new < old)
    elif key in ("pp_cuts", "pp_schedule", "cp_comm_type", "sharding_strategy", "framework"):
        direction = True
    elif key in _PREFETCH or key in ("micro_batch", "async_reduce_scatter_overlap", "wrap_blocks"):
        direction = new < old
    else:
        direction = new > old
    exposed = sum(cats.get(c, 0) for c in targets[key]) if direction else 0
    saving = exposed
    if key == "framework":
        # Switching implementation cannot eliminate the entire model state.
        saving = exposed // 2
    elif exposed and key in ("tp_size", "cp_size", "pp_size", "ep_size", "fsdp_size"):
        saving = exposed * (new - old) // new
    elif exposed and key == "checkpoint" and layers:
        # Allow one block of live activations during recomputation.
        saving = exposed * (len(new) - len(old)) // (layers - len(old) + 1)
    elif exposed and old and key in (*_PREFETCH, "micro_batch", "wrap_blocks", "loss_tile_tokens"):
        saving = exposed * (old - new) // old
    return row["peak_bytes"] - saving, exposed


def search_configurations(model_graph, plan=None, *, cards=None, global_batch=None, space=None,
                          capacity_bytes=None, budget=None, top_k=5, framework_factory=None,
                          host_capacity_bytes=None, prune=True, capabilities=None, allow_offload=False,
                          resume_from=None, stop_on_unresolved=False, context_id=None):
    """Minimize the largest per-rank allocated peak in a finite space, without training."""
    _positive("top_k", top_k)
    if host_capacity_bytes is not None:
        _positive("host_capacity_bytes", host_capacity_bytes)
    if capabilities is None:
        capabilities = {}
    if not isinstance(capabilities, dict) or set(capabilities) - _AXES or any(
            not isinstance(v, list) or not v for v in capabilities.values()):
        raise ValueError("Capabilities must map search axes to nonempty lists of supported values")
    for key, value in (("budget", budget), ("capacity_bytes", capacity_bytes), ("cards", cards)):
        if value is not None:
            _positive(key, value)
    assumptions = ["Offline configuration estimates; validate the target framework and backend before deployment.",
                   "Rank layout from fastest to slowest: TP, CP, PP, DP. Device ids are not assigned by search."]
    if plan is None:
        _positive("cards", cards)
        plan = TrainingPlan(framework_profile="pytorch_2.10_fsdp2", world_size=cards, fsdp_size=cards)
        assumptions.append("Starting plan: PyTorch 2.10 FSDP2, BF16, fused AdamW, full training, no CPU offload.")
    elif cards is not None and plan.world_size != cards:
        raise ValueError("cards conflicts with plan.world_size")
    if plan.inference_only or plan.num_steps < 2:
        raise ValueError("Search requires training with at least two simulated steps")
    if plan.framework_profile.startswith("custom") and not framework_factory and plan.runtime_spec is None:
        raise ValueError("Custom training requires a runtime_spec or a framework_factory")
    raw = model_graph if isinstance(model_graph, dict) else model_graph.to_dict()
    graph = ModelGraphSpec.from_dict(raw) if isinstance(model_graph, dict) else model_graph
    if not graph.blocks or len(set(b.name for b in graph.blocks)) != len(graph.blocks):
        raise ValueError("Graph must have non-empty, uniquely named blocks")
    if not any(n.op in ("cross_entropy", "chunked_cross_entropy", "square_mean_loss")
               for block in graph.blocks for n in block.ops):
        raise ValueError("Training search needs a supported loss operator to seed backward")
    symbolic = any(t["shape"] and t["shape"][0] == "B" for t in raw.get("inputs", ()))
    batch = _positive("B", graph.dims.get("B", graph.inputs[0].shape[0] if graph.inputs and graph.inputs[0].shape else 1))
    if "B" not in graph.dims:
        assumptions.append(f"Microbatch inferred from the first input (fallback 1): {batch}")
    dp = _data_parallel(plan)
    total = batch * dp * plan.grad_accum_steps if global_batch is None else _positive("global_batch", global_batch)
    if total % dp and space != "auto" and (space is None or not set(space).intersection({"tp_size", "cp_size", "pp_size"})):
        raise ValueError("Global batch must be divisible by data parallel size")
    automatic = space == "auto"
    fixed_runtime = framework_factory is not None or plan.runtime_spec is not None or plan.framework_profile.startswith("custom")
    strategies = []
    frameworks = []
    if (automatic or space is None) and not fixed_runtime and plan.world_size > 1:
        allowed = capabilities.get("sharding_strategy", ALL_STRATEGIES)
        frameworks = [f for f in STRATEGIES if f in capabilities.get("framework", STRATEGIES)]
        strategies = [s for s in ALL_STRATEGIES if s in allowed and any(s in STRATEGIES[f] for f in frameworks) and
                      (_strategy_shards(s, plan.world_size if automatic else dp) or (automatic and s == "none"))]
        frameworks = [f for f in frameworks if set(strategies).intersection(STRATEGIES[f])]
        if not strategies:
            raise ValueError("No supported framework and sharding_strategy for the requested topology")
    if automatic:
        if budget is None:
            budget = 32
            assumptions.append("Automatic search defaults to 32 successful simulations. Set budget explicitly to change it.")
        space = _automatic_space(graph, plan, total, symbolic, allow_offload, strategies, frameworks)
        assumptions.append("Automatic exploration uses graph structure and assumed implementation variants. "
                           "Only a completed run ranks the entire declared space.")
        for key, allowed in capabilities.items():
            if key in space and key != "checkpoint":
                space[key] = [v for v in space[key] if v in allowed]
    elif allow_offload:
        raise ValueError("allow_offload requires automatic search. For explicit spaces list the offload axes.")
    axes = _axes(graph, plan, space, batch, total, symbolic, strategies, frameworks)
    pins = {}
    baselines = {}
    if "sharding_strategy" in axes:
        if fixed_runtime:
            raise ValueError("Cannot switch sharding_strategy with a fixed custom runtime or framework_factory")
        selected = axes.get("framework", [default_framework(s) for s in axes["sharding_strategy"]])
        pins = {f: VERSIONS[f] for f in selected}
        baselines = describe_baselines(pins, axes["sharding_strategy"])
        assumptions.append("Fixed framework search targets: " + ", ".join(f"{f} {v}" for f, v in pins.items())
                           + ". Presets approximate release behavior. Target support is unverified.")
        if "deepspeed" in pins:
            assumptions.append("ZeRO models state placement without exact bucket timing.")
        if {"megatron_core", "mindspeed"} & pins.keys():
            assumptions.append("MCore and MindSpeed use the same MCore 0.12.1 buffer model at workload precision. "
                               "Main gradients default to reduction precision. Distributed optimizer uses "
                               "per-tensor partitioning instead of flat bucket offsets. In-place collectives, "
                               "bucket timing and other vendor-specific buffers are not individually modeled.")
        if "use_fused_rmsnorm" in axes:
            assumptions.append("MindSpeed fused RMSNorm retains the input and FP32 inverse RMS. "
                               "Verify kernel workspace, epsilon and numerical equivalence on the target.")
    elif framework_factory is None:
        assumptions.append(f"Using {plan.framework_profile} runtime rules without a source-verified event program.")
    if plan.op_workspace_bytes == 0:
        assumptions.append("No extra plan-level op_workspace_bytes. Operator-specific graph allocations still apply.")
    if "ep_size" in axes or plan.ep_size > 1:
        assumptions.append("Expert parallelism uses an evenly partitioned expert dimension within DP.")
    if "pp_size" in axes and "pp_schedule" not in axes and plan.pp_schedule == "none":
        assumptions.append("New pipeline stages use 1F1B with contiguous placement.")
    if "micro_batch" in axes and len(axes["micro_batch"]) > 1:
        assumptions.append("Batch-dependent graph dimensions use symbolic B; fixed numeric shapes stay fixed.")
    if any(any(axes.get(k, [getattr(plan, k)])) for k in
           ("cpu_offload_params", "cpu_offload_optimizer", "activation_offload")):
        assumptions.append("CPU offload is permitted. Host capacity, transfer time and throughput are not optimized.")
    if capacity_bytes is not None:
        assumptions.append("Capacity is an allocated budget. Allow separately for reserved memory and external allocations.")
    assumptions.extend([
        "Balanced minimizes recomputation, tiled projection replay and communication event count within capacity or 110% of minimum. "
        "This proxy does not estimate throughput, overlap or link bandwidth.",
        "Host budget covers all ranks on one host, resident states, offloaded gradients and a full update of "
        "checkpoint transfers. Excludes loading, transient optimizer scratch and OS overhead.",
        "Only declared axes and supplied capability restrictions are checked. Validate target kernel support.",
    ])
    if "flash_attention" in axes:
        assumptions.append("Flash attention assumes equivalent masking, scale, dropout and target support. "
                           "Only explicit private QK-softmax-cast-PV chains are transformed.")
    if "loss_tile_tokens" in axes:
        assumptions.append("Positive loss tiles require equivalent fused linear cross entropy with FP32 loss tiles.")
    if global_batch is None:
        assumptions.append(f"Global batch inferred from starting microbatch, DP and accumulation: {total}.")
    if "sharding_strategy" not in axes and set(axes) & {"tp_size", "cp_size", "pp_size"}:
        assumptions.append("Changing model parallelism also changes DP and accumulation. When omitted, "
                           "the FSDP shard size is the GCD of the original group size and new DP.")
    graph_cache = {"original": graph}
    plan = replace(plan, rank=0, pp_stage=0)

    def materialize(choice):
        return prepare_configuration(raw, plan, choice, total, cache=graph_cache)

    def predict(choice):
        micro = choice.get("micro_batch", batch)
        try:
            candidate, local = materialize(choice)
            policy = cp_policy(candidate, local)
            framework = framework_for_plan(local)
            settings = {**_plan_dict(local), **choice, "framework": framework, "micro_batch": micro,
                        "checkpoint": [b.name for b in candidate.blocks if b.checkpoint],
                        "cpu_offload_optimizer": local.effective_cpu_offload_optimizer,
                        "bwd_prefetch": local.effective_bwd_prefetch}
            settings["cp_comm_type"] = policy["cp_comm_type"]
            for k, allowed in capabilities.items():
                if k == "cp_comm_type" and local.cp_size == 1:
                    continue
                value = settings.get(k, {"loss_tile_tokens": 0, "wrap_blocks": 1, "pp_cuts": (),
                                         "flash_attention": False, "use_fused_rmsnorm": False}.get(k))
                if isinstance(value, tuple):
                    value = list(value)
                if not any(type(a) is type(value) and a == value for a in allowed):
                    raise ValueError(f"Unsupported by target: {k}={value}")
            offload = local.effective_cpu_offload_optimizer or local.activation_offload
            placements = _placements(candidate, local)
            bound = max(r[1] for r in placements)
            host = sum(r[2] for r in placements)
            metadata = dict(micro_batch=micro, grad_accum_steps=local.grad_accum_steps,
                            framework=framework, framework_version=local.resolved_runtime_spec().version,
                            sharding_strategy=choice.get("sharding_strategy", local.sharding_strategy),
                            framework_profile=local.framework_profile,
                            fsdp_size=local.fsdp_size, reshard_after_forward=local.reshard_after_forward,
                            dp_size=_data_parallel(local), uses_offload=offload, host_static_budget_bytes=host)
            metadata["cp_policy"] = policy
            if pins:
                metadata["framework_baseline"] = get_baseline(framework, metadata["sharding_strategy"]).key
            if not framework_factory:
                metadata["lower_bound_bytes"] = bound
            if host_capacity_bytes is not None and host > host_capacity_bytes:
                raise ValueError("Host budget exceeded by states and offloaded gradients")
        except UnmodeledConfiguration:
            raise
        except ValueError as exc:
            raise InvalidConfiguration(str(exc)) from exc

        def simulate():
            try:
                row = _evaluate(candidate, local, framework_factory, placements)
                tile = choice.get("loss_tile_tokens")
                if tile and "S" in graph.dims:
                    row["cost_proxy"]["tile_projection_replays"] = (
                        math.ceil(micro * graph.dims["S"] / local.cp_size / tile) * local.grad_accum_steps)
                if host_capacity_bytes is not None and row["host_budget_used_bytes"] > host_capacity_bytes:
                    raise ValueError("Host budget exceeded including offloaded activation boundaries")
                return row
            except UnmodeledConfiguration:
                raise
            except ValueError as exc:
                raise InvalidConfiguration(str(exc)) from exc

        return DeferredPeak(metadata, simulate)

    keys = list(axes)
    initial = (0,) * len(keys)
    seeds = []
    linked = None
    if automatic or "sharding_strategy" in axes:
        def linked(choice):
            return _linked_neighbors(axes, keys, choice, plan, total)

        origin = {k: axes[k][0] for k in keys}
        covered = set()
        if "framework" in axes and _topology_check(origin, plan, total, batch) is True:
            covered.add(origin["framework"])
        seeded = set()
        trials = [initial]
        for axis, neighbor in linked(origin):
            if automatic and axis in ("tp_size", "cp_size", "pp_size", "ep_size") and axis not in seeded:
                seeds.append((axis, neighbor, 1))
                seeded.add(axis)
            if axis in ("framework", "sharding_strategy"):
                family = axes["framework"][neighbor[keys.index("framework")]] if "framework" in axes else None
                first = family and family not in covered
                seeds.append((axis, neighbor, 2 if first else 3))
                trials.append(neighbor)
                covered.add(family)
        # Include a framework-specific alternative before focusing the remaining
        # budget on the most promising branch. Keep each trial in its own family.
        if automatic and "framework" in axes:
            for trial in trials:
                family = axes["framework"][trial[keys.index("framework")]]
                strategy = axes["sharding_strategy"][trial[keys.index("sharding_strategy")]]
                options = []
                if family == "mindspeed":
                    options.append("use_fused_rmsnorm")
                if family == "deepspeed":
                    options.append("cpu_offload_optimizer")
                    if strategy == "zero3":
                        options.append("cpu_offload_params")
                if family == "pytorch" and strategy == "ddp":
                    options.append("gradient_as_bucket_view")
                for key in options:
                    if key in seeded or len(axes.get(key, ())) < 2:
                        continue
                    j = keys.index(key)
                    point = trial[:j] + (1 - trial[j],) + trial[j+1:]
                    candidate = {k: axes[k][i] for k, i in zip(keys, point)}
                    if _topology_check(candidate, plan, total, batch) is True:
                        # Trial the graph variant before additional placement variants.
                        seeds.append((key, point, 2 if key == "use_fused_rmsnorm" else 3))
                        seeded.add(key)
        # Seed alternative operator implementations even when the starting
        # peak occurs outside the loss / attention region.
        for key in ("cpu_offload_params", "flash_attention", "loss_tile_tokens"):
            if automatic and len(axes.get(key, ())) > 1:
                j = keys.index(key)
                seeds.append((key, initial[:j] + (1,) + initial[j+1:], 2))
        # FSDP1 exposes both FULL_SHARD and SHARD_GRAD_OP through reshard_after_forward.
        if "fsdp1" in axes.get("sharding_strategy", ()) and len(axes.get("reshard_after_forward", ())) > 1:
            other = {**origin, "sharding_strategy": "fsdp1", "reshard_after_forward": axes["reshard_after_forward"][1]}
            if "framework" in axes:
                other["framework"] = "pytorch"
            width = math.prod(other.get(k, getattr(plan, k)) for k in ("tp_size", "cp_size", "pp_size"))
            if plan.world_size % width == 0 and _fit_strategy(other, axes, plan.world_size // width):
                seeds.append(("reshard_after_forward", tuple(axes[k].index(other[k]) for k in keys), 2))

    layers = len(checkpoint_names(graph, "all"))

    def priority(row, key, old, new):
        prior, weight = _priority(row, key, old, new, layers=layers)
        # Reserve priorities 0..3 for the baseline and initial coverage trials.
        return max(4, prior), weight

    if resume_from is not None and framework_factory and context_id is None:
        raise ValueError("Supply a stable context_id when resuming with a custom framework_factory")
    context = [raw, _plan_dict(plan), total, host_capacity_bytes, capabilities, automatic, pins, baselines,
               framework_factory is not None, context_id]
    report = optimize_configurations(
        {}, axes, predict, budget=budget, capacity_bytes=capacity_bytes, top_k=top_k, prune=prune,
        attempt_limit=max(128, 16 * budget) if automatic else None, priority_fn=priority, linked=linked, seeds=seeds,
        is_valid=lambda choice: _topology_check(choice, plan, total, batch),
        group_by="framework" if pins else None,
        resume_from=resume_from, stop_on_unresolved=stop_on_unresolved, context_id=context)
    report.update({
        "workload": {"sequence_length": graph.dims.get("S"), "trainable_scope": plan.trainable_scope,
                     "optimizer": plan.optimizer, "compute_dtype": plan.compute_dtype,
                     "loss_ops": [n.op for b in graph.blocks for n in b.ops
                                  if n.op in ("cross_entropy", "chunked_cross_entropy", "square_mean_loss")],
                     "parameter_elements": graph.manifest.summary()["device_parameter_elements"]},
        "model": graph.manifest.name, "cards": plan.world_size, "global_batch": total, "base_plan": _plan_dict(plan),
        "automatic": automatic, "host_capacity_bytes": host_capacity_bytes, "capabilities": capabilities,
        "assumptions": assumptions, "framework_versions": pins, "framework_baselines": baselines,
        "framework_best_ids": {f: report.get("group_minimum_ids", {}).get(f) for f in pins},
    })
    for solution in report["solutions"].values():
        candidate, local = materialize(solution["choice"])
        solution.update(plan=_plan_dict(local), graph=candidate.to_dict())
    return report
