"""Common single-run and candidate prediction boundary.

ctx = prepare_prediction_context(global_graph, plan, global_batch=32, facts=facts, evidence_root=root)
point = prepare_candidate(ctx, {"micro_batch": 2})
bound = point.resident_lower_bound
summary = predict(point)  # equivalent to predict(ctx, {"micro_batch": 2})
detail = predict_rank(point, rank=0)  # original PredictionResult including review and event table

Candidate configuration is a delta over the complete context, in prepare_configuration vocabulary.
The predictor has no budget, pruning, priority or ranking policy.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
from hashlib import sha256
import json
from pathlib import Path

from .candidate_evidence import CandidateEvidence
from .config import TrainingPlan
from .configuration import _AXES, candidate_base_plan, prepare_configuration
from .engine import _complete_review, _execute_simulation, _prepare_simulation
from .facts import apply_facts, extract_facts, verify_facts, check_model_config
from .framework_spec import FrameworkSpec, _digest, _file
from .frameworks.baselines import (ALL_STRATEGIES, STRATEGIES, default_framework, framework_for_plan,
                                   get_baseline, source_version)
from .frameworks.knowledge import legal_shards
from .ir import ModelGraphSpec
from .optimizer import UnmodeledConfiguration
from .parallel import lower_parallel
from .schema import StaticLedger
from .source_integrity import read_complete
from .source_placement import placement_defaults
from .static_model import compute_static_ledger


@dataclass(frozen=True)
class PredictionContext:
    graph: dict
    plan: TrainingPlan
    global_batch: int | None
    evidence_root: Path
    facts: dict | None
    framework_sources: dict
    training_requirements: dict
    framework_spec: FrameworkSpec | None
    framework_factory: object
    source_lookup: dict | None
    model_files: tuple = ()
    source_recipe: dict | None = field(default=None, repr=False)
    _cache: dict = field(default_factory=dict, repr=False, compare=False)
    _traces: dict = field(default_factory=dict, repr=False, compare=False)
    _fingerprint: str = field(init=False, repr=False)

    def fingerprint(self):
        inputs = [self.graph, self.plan.to_dict(), self.global_batch, self.facts,
                  self.framework_sources, self.training_requirements, self.source_lookup,
                  self.framework_spec.data if self.framework_spec else None]
        if self.source_recipe:
            inputs.append(self.source_recipe)
        return _digest(inputs)

    def __post_init__(self):
        object.__setattr__(self, "_fingerprint", self.fingerprint())

    def check(self, target=None):
        if self.fingerprint() != self._fingerprint:
            raise ValueError("Prediction context changed. Prepare a new context.")
        for path, digest in self.model_files:
            read_complete(path, digest)
        for report in (self.facts, target if target is not self.facts else None):
            for name, digest in (report or {}).get("files", {}).items():
                read_complete(_file(self.evidence_root, name), digest)


@dataclass(frozen=True)
class _Rank:
    graph: ModelGraphSpec
    plan: TrainingPlan
    program: FrameworkSpec | None
    facts: dict | None
    inputs: tuple
    layout: tuple
    ledger: StaticLedger
    bound: int


@dataclass(frozen=True)
class PreparedCandidate:
    context: PredictionContext
    _choice: dict | None
    framework: str
    _ranks: tuple[_Rank, ...] = field(repr=False)
    _summary: dict = field(default_factory=dict, repr=False, compare=False)

    @property
    def choice(self):
        return deepcopy(self._choice)

    @property
    def graph(self):
        """Global graph after candidate transformations and source-derived events."""
        return deepcopy(self._ranks[0].inputs[0])

    @property
    def plan(self):
        return deepcopy(self._ranks[0].inputs[1])

    @property
    def rank_lower_bounds(self):
        return [r.bound for r in self._ranks]

    @property
    def resident_lower_bound(self):
        return max(self.rank_lower_bounds)

    @property
    def cpu_memory_bytes(self):
        return max(r.ledger.cpu_resident_bytes for r in self._ranks)

    @property
    def static(self):
        audits = [r.inputs[3]["audit"] for r in self._ranks]
        return dict(resident_lower_bound=self.resident_lower_bound, rank_lower_bounds=self.rank_lower_bounds,
                    cpu_memory_bytes=self.cpu_memory_bytes,
                    rank_cpu_bytes=[r.ledger.cpu_resident_bytes for r in self._ranks],
                    rank_gradient_capacity_bytes=[r.ledger.model_state_capacity_bytes["gradient"] for r in self._ranks],
                    rank_ids=[r.plan.rank for r in self._ranks],
                    assumptions=list(dict.fromkeys(s for a in audits for s in a["assumptions"])),
                    unresolved=list(dict.fromkeys(s for r in self._ranks for s in (
                        *r.ledger.unknown_items, *r.inputs[0].unknown_items, *_pending(r.inputs[3]["audit"])))),
                    resolved_config=self.resolved_config)

    @property
    def resolved_config(self):
        graph, plan, _, profile = self._ranks[0].inputs
        return dict(framework=self.framework, version=profile["version"],
                    execution_sha256=profile["audit"]["execution_rules"]["sha256"],
                    graph_rebuilt=("branch_graph", (self._choice or {}).get("micro_batch")) in self.context._cache,
                    plan=deepcopy(plan.to_dict()), dims=dict(graph.dims),
                    backend=deepcopy(profile["audit"]["backend"]), choice=self.choice or {},
                    tile_schedule=deepcopy(profile["audit"].get("tile_schedule")),
                    hardware=deepcopy(profile["audit"]["hardware"]),
                    overrides=deepcopy(profile["audit"].get("candidate", {}).get("overrides", {})),
                    global_batch=_batch(graph, plan),
                    checkpoint=[b.name for b in graph.blocks if b.checkpoint])


def _batch(graph, plan):
    micro = graph.dims.get("B", graph.inputs[0].shape[0] if graph.inputs and graph.inputs[0].shape else 1)
    dp = plan.world_size // (plan.tp_size * plan.cp_size * plan.pp_size)
    return micro * dp * plan.grad_accum_steps


def _resolve_batch(graph, plan, facts, total):
    """Resolve the workload once, before applying any candidate changes."""
    if plan.inference_only:
        return plan, total
    derived = (facts or {}).get("derived", {})
    locked = (facts or {}).get("locked", {}).get("grad_accum_steps")
    if locked and plan.accumulation_is_default:
        plan = replace(plan, grad_accum_steps=locked["value"])
    cli = derived.get("cli:num_microbatches")
    explicit = derived.get("config:global_batch_size", {}).get("value")
    source_micro = derived.get("graph:B", {}).get("value")
    if cli:
        # apply_facts fills missing accumulation before constructing the plan.
        # Preserve an explicit override for standalone review, including the
        # original CLI alternative. A supplied global batch still takes priority.
        explicit = cli["value"] * cli["micro_batch_size"] * cli["dp_size"]
        source_micro = cli["micro_batch_size"]
        if (total is None and "config:global_batch_size" not in derived
                and not plan.accumulation_is_default and plan.grad_accum_steps != cli["value"]):
            # Preserve an explicitly reviewed plan. Freeze its workload for every
            # candidate while keeping the CLI alternative visible in the audit.
            explicit = plan.grad_accum_steps * source_micro * cli["dp_size"]
    if explicit is not None:
        if total is not None and total != explicit:
            raise ValueError("Fixed global_batch conflicts with trainer configuration or CLI")
        total = explicit
    if total is None:
        return plan, None
    micro = graph.get("dims", {}).get("B")
    if micro is None:
        inputs = graph.get("inputs", [])
        micro = inputs[0]["shape"][0] if inputs and inputs[0]["shape"] else 1
    if type(micro) is not int or micro <= 0:
        raise ValueError("Supply a positive integer batch dimension B")
    if source_micro is not None and micro != source_micro:
        raise ValueError(f"Base graph B={micro} conflicts with trainer micro batch {source_micro}")
    dp = plan.world_size // (plan.tp_size * plan.cp_size * plan.pp_size)
    if cli and cli["dp_size"] != dp:
        raise ValueError("Base data parallel size conflicts with trainer CLI")
    accum, remainder = divmod(total, dp * micro)
    # An explicit candidate may have a valid factorization even when the base does not.
    if not remainder and accum:
        if locked and locked["value"] != accum:
            raise ValueError("Locked grad_accum_steps conflicts with global_batch")
        plan = replace(plan, grad_accum_steps=accum)
    return plan, total


def _pending(audit):
    return [*audit["warnings"], *audit["pending_questions"], *audit["source_analysis"]["pending"]]


def _base_plan(plan, fixed, reports, original):
    if isinstance(plan, TrainingPlan):
        return plan
    values = dict(plan or {})
    for key, value in fixed.items():
        if key in TrainingPlan.__dataclass_fields__:
            values.setdefault(key, value)
    family = fixed.get("framework")
    if family in (None, "pytorch", "deepspeed"):
        values = placement_defaults(values, original or reports.get(family))
    strategy = values.get("sharding_strategy")
    if "framework_profile" not in values and strategy in ALL_STRATEGIES:
        rule = get_baseline(family or default_framework(strategy), strategy)
        original = original or reports.get(rule.framework)
        values.update(framework_profile=rule.profile, sharding_strategy=rule.placement)
        if rule.overlay is not None:
            values.setdefault("runtime_spec", rule.overlay)
        if original:
            values = apply_facts(values, original)
        sizes_in = [values.get(k, 1) for k in ("world_size", "tp_size", "cp_size", "pp_size")]
        if any(type(size) is not int or size <= 0 for size in sizes_in):
            raise ValueError("Expected positive integer parallel sizes")
        world, tp, cp, pp = sizes_in
        dp = world // (tp * cp * pp)
        sizes = legal_shards(strategy, dp)
        if not sizes or values.get("fsdp_size", sizes[-1]) not in sizes:
            raise ValueError(f"Incompatible {strategy} placement for DP={dp}")
        values.setdefault("fsdp_size", sizes[-1])
        if rule.framework == "fsdpturbo":
            values.setdefault("fsdp_mesh_ndim", 2)
        if rule.main_grad_from_reduction and not original:
            values.setdefault("main_grad_dtype", values.get("reduce_dtype", TrainingPlan.reduce_dtype))
        return TrainingPlan.from_dict(values)
    elif not original and reports:
        original = reports.get(framework_for_plan(TrainingPlan.from_dict(values)))
    return TrainingPlan.from_dict(apply_facts(values, original) if original else values)


def prepare_prediction_context(model_graph=None, plan=None, *, global_batch=None, facts=None,
                               evidence_root=None, framework_spec=None, framework_factory=None,
                               framework_sources=None, training_requirements=None, source_lookup=None,
                               model_source=None, signature=None, model_config=None, config_source=None,
                               config_section=None, base_model_config=None, module_sources=(), trainer=None,
                               hardware_profile=None):
    """Snapshot one workload. framework_sources maps a framework name to a fact report or extraction kwargs."""
    root = Path(evidence_root or Path.cwd()).resolve()
    original = verify_facts(facts, root) if facts is not None else None
    model_files = ()
    recipe = None
    if model_source is not None:
        if model_graph is not None or signature is None:
            raise ValueError("Use model_source with a signature or an existing model_graph")
        from .ast_graph import symbolic_graph_from_source
        from .decoder_source import bind_signature
        signature = bind_signature(signature, original, root)
        module_sources = tuple(Path(p) for p in module_sources)
        if signature.get("architecture") != "decoder":
            recipe = dict(signature=deepcopy(signature), config_section=config_section,
                          module_sources=[str(p.absolute()) for p in module_sources])
            for key, value in (("model_source", model_source), ("model_config", model_config),
                               ("config_source", config_source)):
                if value is not None:
                    recipe[key] = str(Path(value).absolute())
        paths = [Path(p).resolve() for p in (model_source, model_config, config_source, base_model_config,
                                           trainer, *module_sources) if p]
        model_files = tuple((p, sha256(read_complete(p)).hexdigest()) for p in paths)
        model_graph = symbolic_graph_from_source(Path(model_source), signature,
            model_config=Path(model_config) if model_config else None, config_section=config_section,
            config_source=Path(config_source) if config_source else None,
            base_model_config=Path(base_model_config) if base_model_config else None,
            module_sources=module_sources, trainer=Path(trainer) if trainer else None)
        for note in model_graph["manifest"]["notes"]:
            if note.startswith("configuration_source_sha256=") and not config_source:
                name = model_graph["manifest"]["source_files"][-1]
                model_files += ((paths[0].with_name(name), note.split("=", 1)[1]),)
        inference = plan.inference_only if isinstance(plan, TrainingPlan) else (plan or {}).get("inference_only")
        if not signature.get("loss") and not inference:
            raise ValueError("Supply an explicit training loss in the input signature")
    elif trainer or base_model_config or module_sources:
        raise ValueError("Extra source files require model_source")
    if model_source is not None and signature.get("architecture") != "decoder":
        projections = {name for b in model_graph["blocks"] for n in b["ops"]
                       if n["op"] == "linear" for name in n["params"]}
        for param in model_graph["manifest"]["parameters"]:
            if param["name"] in projections:
                param["tp_axis"] = "col"
        if projections:
            model_graph["unknown_items"].append("Source-only TP assumes column-parallel linear projections and "
                                                "gathered features before replicated inputs.")
        loss = signature.get("loss")
        if loss:
            if loss not in ("square_mean_loss", "cross_entropy"):
                raise ValueError("Unsupported training loss")
            inputs = [model_graph["blocks"][-1]["outputs"][0]]
            if loss == "cross_entropy":
                shape = signature.get("labels_shape")
                if not shape or any(type(d) is not int or d < 1 for d in shape):
                    raise ValueError("Supply labels_shape for cross entropy")
                inputs.append("__labels")
                model_graph["inputs"].append(dict(name="__labels", dtype="int64", shape=shape))
            model_graph["blocks"].append(dict(name="__loss", inputs=inputs, outputs=["__value"],
                is_loss_block=True, ops=[dict(id="__loss", op=loss, phase="loss", inputs=inputs, outputs=["__value"])]))
        # The training entry point treats the first input dimension as microbatch.
        # Other tensors may be masks or indices, so require explicit opt-in for multi-input models.
        inputs = model_graph["inputs"]
        batch_names = signature.get("batch_inputs", list(signature["inputs"]) if len(signature["inputs"]) == 1 else [])
        if batch_names:
            if not isinstance(batch_names, list) or not set(batch_names) <= set(signature["inputs"]):
                raise ValueError("batch_inputs must name forward inputs")
            batch = inputs[0]["shape"][0]
            if inputs[0]["name"] not in batch_names:
                raise ValueError("First input must carry the batch dimension")
            for item in inputs:
                if item["name"] in batch_names or item["name"] == "__labels":
                    if not item["shape"] or item["shape"][0] != batch:
                        raise ValueError("Inconsistent batch dimension in source signature")
                    item["shape"] = ["B", *item["shape"][1:]]
            model_graph["dims"]["B"] = batch
    if model_graph is None:
        raise ValueError("A model graph or source is required")
    graph = deepcopy(model_graph if isinstance(model_graph, dict) else model_graph.to_dict())
    fixed = deepcopy(training_requirements or {})
    if global_batch is None:
        global_batch = fixed.get("global_batch")
    if global_batch is not None and (type(global_batch) is not int or global_batch < 1
                                     or fixed.get("global_batch", global_batch) != global_batch):
        raise ValueError("Invalid or conflicting global_batch")
    reports = {}
    for key, value in (framework_sources or {}).items():
        reports[key] = (verify_facts(value, root) if "request" in value else extract_facts(root, **value))
        if not reports[key]["files"]:
            raise ValueError(f"Empty evidence for {key}. Omit the entry to use a preset.")
    plan = _base_plan(plan, fixed, reports, original)
    from .hardware import bind_hardware
    plan = bind_hardware(plan, hardware_profile)
    unknown = set(reports) - set(STRATEGIES) - {framework_for_plan(plan)}
    if unknown:
        raise ValueError(f"Unknown framework source keys: {sorted(unknown)}")
    same = reports.get(framework_for_plan(plan))
    if same and original and same != original:
        raise ValueError("Supply one combined fact report for the original framework")
    original = original or same
    if framework_spec and framework_factory:
        raise ValueError("Supply either a bound framework_spec or a per-rank framework_factory")
    if original:
        check_model_config(graph.get("manifest", {}).get("notes", []), original, root)
    plan, global_batch = _resolve_batch(graph, plan, original, global_batch)
    if "agent_review" in graph:
        from .graph_review import verify_review
        verify_review(graph, plan, original, root)
    return PredictionContext(graph, deepcopy(plan), global_batch, root, original, reports, fixed,
                             deepcopy(framework_spec), framework_factory, deepcopy(source_lookup), model_files, recipe)


def _validate_fixed(context, graph, plan, framework, choice):
    shape = graph.inputs[0].shape if graph.inputs else ()
    strategy = plan.sharding_strategy
    if strategy == "custom" and framework in ("mindspeed", "megatron_core"):
        if plan.resolved_runtime_spec().opt_shard_mode == "fsdp":
            strategy = "distributed_optimizer"
    values = {**plan.to_dict(), **graph.dims, "framework": framework,
              "sharding_strategy": choice.get("sharding_strategy", strategy),
              "global_batch": _batch(graph, plan), "seq_len": graph.dims.get("S", shape[1] if len(shape) > 1 else None),
              "micro_batch": graph.dims.get("B", shape[0] if shape else 1),
              "checkpoint": any(b.checkpoint for b in graph.blocks)}
    for key, value in context.training_requirements.items():
        if key in ("rank_order", "rank_devices", "cp_lengths", "tp_splits", "ep_expert_counts", "ep_dispatch_splits"):
            if key not in values or _digest(values[key]) != _digest(value):
                raise ValueError(f"Fixed training requirement {key} was not preserved")
            continue
        if key not in values or values[key] != value or type(values[key]) is not type(value):
            raise ValueError(f"Fixed training requirement {key}={value!r} was not preserved")


def _unchanged_choice(base, choice, batch):
    """Avoid repartitioning a reviewed rank-local program for an identity choice."""
    identity = dict(micro_batch=batch, checkpoint="original", wrap_blocks=1, pp_cuts="auto",
                    loss_tile_tokens=0, flash_attention=False, use_fused_rmsnorm=False)
    for name, value in choice.items():
        if name not in _AXES or name in ("framework", "sharding_strategy"):
            return False
        expected = identity.get(name, getattr(base, name, None))
        if expected is None or type(value) is not type(expected) or value != expected:
            return False
    return True


def _branch_graph(ctx, choice):
    """Re-lower only batch-specialized source paths. Keep the original workload and evidence."""
    micro = (choice or {}).get("micro_batch")
    if not ctx.source_recipe or type(micro) is not int or micro < 1 or micro == ctx.graph["dims"].get("B"):
        return ctx.graph
    key = ("branch_graph", micro)
    if key in ctx._cache:
        return ctx._cache[key]
    inputs = {t["name"]: t["shape"] for t in ctx.graph["inputs"]}
    for note in ctx.graph["manifest"]["notes"]:
        if note.startswith("shape_guard="):
            name, axis, expected = json.loads(note.partition("=")[2])
            if inputs[name][axis] == "B" and expected != micro:
                break
    else:
        return ctx.graph
    recipe = deepcopy(ctx.source_recipe)
    signature = recipe["signature"]
    for name, shape in inputs.items():
        if shape and shape[0] == "B":
            if name == "__labels":
                signature["labels_shape"] = [micro, *signature["labels_shape"][1:]]
            else:
                item = signature["inputs"][name]
                item["shape"] = [micro, *item["shape"][1:]]
    try:
        rebuilt = prepare_prediction_context(**recipe, plan=ctx.plan)
    except (ValueError, SyntaxError, NotImplementedError) as exc:
        ctx.check()
        raise UnmodeledConfiguration(f"Rebuild source graph for micro_batch={micro}: {exc}") from exc
    ctx.check()
    if rebuilt.model_files != ctx.model_files:
        raise ValueError("Model dependencies changed during graph reconstruction")
    old = ModelGraphSpec.from_dict(ctx.graph).manifest
    new = ModelGraphSpec.from_dict(rebuilt.graph).manifest
    if (old.parameters, old.buffers) != (new.parameters, new.buffers):
        raise UnmodeledConfiguration("Rebuilt branch changes model parameters or buffers. Verify model ownership.")
    ctx._cache[key] = rebuilt.graph
    return rebuilt.graph


def _materialize(ctx, choice):
    base = ctx.plan
    original = framework_for_plan(base)
    if "sharding_strategy" in choice and choice["sharding_strategy"] not in ALL_STRATEGIES:
        raise ValueError("Unknown sharding_strategy")
    target = choice.get("framework") or (default_framework(choice["sharding_strategy"])
                                         if "sharding_strategy" in choice else original)
    if not isinstance(target, str):
        raise ValueError("Expected a framework name")
    # Reject modified snapshots before they can populate the graph transformation cache.
    ctx.check(ctx.framework_sources.get(target))
    switched = original != target
    inputs = ctx.graph.get("inputs", ())
    batch = ctx.graph.get("dims", {}).get("B", inputs[0]["shape"][0] if inputs and inputs[0]["shape"] else 1)
    if not _unchanged_choice(base, choice, batch):
        base = candidate_base_plan(base, choice, target)
        if "micro_batch" in choice and not any(t["shape"] and t["shape"][0] == "B" for t in ctx.graph["inputs"]):
            if choice["micro_batch"] != batch:
                raise UnmodeledConfiguration("Changing micro_batch requires symbolic B or signature.batch_inputs")
        raw = _branch_graph(ctx, choice)
        cache, total = ctx._cache, ctx.global_batch
        if raw is not ctx.graph:
            cache = ctx._cache.setdefault(("branch_cache", choice["micro_batch"]), {})
            if total is None:
                total = _batch(ModelGraphSpec.from_dict(ctx.graph), ctx.plan)
        graph, plan = prepare_configuration(raw, base, choice, total, cache=cache)
    else:
        graph, plan = ModelGraphSpec.from_dict(ctx.graph), base
    if ctx.global_batch is not None and _batch(graph, plan) != ctx.global_batch:
        raise ValueError("Global batch must be divisible by DP size times micro_batch")
    if not plan.inference_only and "loss_tile_tokens" not in choice:
        from .tiled import apply_source_loss, source_loss
        evidence = ctx.framework_sources.get(target) if switched else ctx.facts
        key = ("source_loss", target)
        if key not in ctx._cache:
            ctx._cache[key] = source_loss(evidence, ctx.evidence_root)
        graph = apply_source_loss(graph, ctx._cache[key])
    return graph, plan, target, switched, batch


def prepare_candidate(context, candidate_config=None, *, rank=None):
    """Build effective per-rank schedules and static ledgers. No dynamic simulation here."""
    if candidate_config is not None and not isinstance(candidate_config, dict):
        raise ValueError("Candidate must be a configuration mapping")
    choice = deepcopy(candidate_config or {})
    graph, plan, framework, switched, base_batch = _materialize(context, choice)
    target = context.framework_sources.get(framework)
    original = context.facts
    selected = target if switched else original
    if switched and selected:
        # An explicit candidate wins over the target trainer's tunable defaults.
        target_defaults = placement_defaults({}, selected)
        if (plan.framework_profile == "pytorch_2.10_fsdp1" and "reshard_after_forward" not in choice
                and "reshard_after_forward" in target_defaults):
            plan = replace(plan, reshard_after_forward=target_defaults["reshard_after_forward"])
        overlap = selected["locked"].get("async_reduce_scatter_overlap")
        if framework == "deepspeed" and overlap and "async_reduce_scatter_overlap" not in choice:
            plan = replace(plan, async_reduce_scatter_overlap=overlap["value"])
    version = source_version(framework, selected)
    if version and "sharding_strategy" in choice:
        try:
            rule = get_baseline(framework, choice["sharding_strategy"], version=version)
        except ValueError as exc:
            raise UnmodeledConfiguration(f"Verify {framework} {version} execution before changing strategy") from exc
        plan = replace(plan, runtime_spec=rule.overlay)
    if (selected and "mesh:replica_axis" in selected["derived"] and not switched
            and (plan.dp_replicas != context.plan.dp_replicas
                 or (choice.get("framework") == "fsdpturbo" and context.plan.fsdp_mesh_ndim is None))):
        plan = replace(plan, fsdp_mesh_ndim=None)
    infer_main_grad = False
    if selected and plan.runtime_spec and framework in STRATEGIES:
        infer_main_grad = any(rule.main_grad_from_reduction and plan.runtime_spec == rule.overlay
                              for rule in (get_baseline(framework, s) for s in STRATEGIES[framework]))
        if infer_main_grad and (switched or context.plan.main_grad_dtype is None):
            plan = replace(plan, main_grad_dtype=selected["locked"].get("main_grad_dtype", {}).get("value"))
    total = _batch(graph, plan) if choice or context.global_batch is not None else None
    if rank is not None and (type(rank) is not int or not 0 <= rank < plan.world_size):
        raise ValueError("Invalid rank")
    ranks = []
    for i in range(plan.world_size) if rank is None else (rank,):
        stage = plan.rank_slot(i) // (plan.tp_size * plan.cp_size) % plan.pp_size
        local = replace(plan, rank=i, pp_stage=stage) if rank is None or i != plan.rank or plan.rank_order else plan
        program = context.framework_spec if not switched else None
        if context.framework_factory:
            program = context.framework_factory(deepcopy(graph), deepcopy(local))
            if program is None:
                raise UnmodeledConfiguration(f"Supply a matching framework program for rank {i}")
            program = deepcopy(program)
        if program and program.data.get("plan_sha256") != _digest(local.to_dict()) and (
                choice or i != context.plan.rank or context.global_batch is not None):
            raise UnmodeledConfiguration(f"Rebind FrameworkSpec to candidate rank {i} using framework_factory")
        if original or target or switched or choice:
            view = CandidateEvidence(original, target, switched, context.plan, local, graph, choice, total,
                                     context._traces, base_batch)
            view.default_main_grad_from_reduction = infer_main_grad
        else:
            view = None
        inputs = _prepare_simulation(graph, local, framework_spec=program, facts=view,
                                     evidence_root=context.evidence_root,
                                     source_lookup=None if switched else context.source_lookup)
        from .graph_review import audit_review
        audit_review(context, graph, local, inputs, switched, candidate_config, view)
        effective_graph, effective_plan, _, _ = inputs
        if choice.get("use_fused_rmsnorm") and inputs[3]["audit"]["backend"].get(
                "operator_support", {}).get("use_fused_rmsnorm") is False:
            raise ValueError("Hardware profile disables use_fused_rmsnorm")
        _validate_fixed(context, effective_graph, effective_plan, framework, choice)
        layout = lower_parallel(effective_graph, effective_plan)
        ledger = compute_static_ledger(layout[0].manifest, effective_plan)
        bound = ledger.resident_steady_bytes
        if local.cpu_offload_params:
            bound = ledger.y4_grad_buffer + ledger.y5_model_buffer + ledger.y6_other_buffer
        if local.inference_only or local.num_steps < 2:
            bound = min(bound, ledger.resident_init_bytes)
        ranks.append(_Rank(graph, local, program, view, inputs, layout, ledger, bound))
    return PreparedCandidate(context, deepcopy(candidate_config), framework, tuple(ranks))


def _point(context, choice, rank=None):
    if isinstance(context, PreparedCandidate):
        if choice is not None:
            raise ValueError("Prepared candidate already has a configuration")
        context.context.check(context.context.framework_sources.get(context.framework))
        checked = set()
        for row in context._ranks:
            if row.program:
                for name, info in row.program.data["files"].items():
                    key = (_file(row.program.evidence_root, name), info["sha256"])
                    if key not in checked:
                        read_complete(*key)
                        checked.add(key)
        return context
    return prepare_candidate(context, choice, rank=rank)


def _execute(row, baseline_events=None):
    result = _execute_simulation(*row.inputs, ledger=deepcopy(row.ledger), layout=row.layout,
                                 baseline_events=baseline_events)
    if row.bound > max(e["peak_bytes"] for e in result.event_table):
        raise AssertionError("Resident lower bound exceeds simulated peak")
    return result


def predict_rank(context, candidate_config=None, *, rank=None, quick=False, sensitivity=True):
    """Detailed single-rank prediction, with all legacy audit and sensitivity reports."""
    if rank is None:
        if isinstance(context, PreparedCandidate):
            rank = context._ranks[0].plan.rank if len(context._ranks) == 1 else context.context.plan.rank
        else:
            rank = context.plan.rank
    if type(rank) is not int:
        raise ValueError("Invalid rank")
    point = _point(context, candidate_config, rank)
    row = next((r for r in point._ranks if r.plan.rank == rank), None)
    if row is None:
        raise ValueError("Rank not in prepared candidate")
    events = [] if sensitivity and not quick and row.program is None else None
    result = _execute(row, events)
    return _complete_review(result, row.graph, row.plan, row.program, row.facts,
                            point.context.evidence_root, point.choice, quick=quick,
                            sensitivity=sensitivity, baseline_events=events[0] if events else None)


def _event_counts(result, plan):
    # Count actual simulated operations in one update. No latency coefficients.
    steady = [e for e in result.event_table if e["step"] == plan.num_steps]
    communication = ("fsdp.all_gather.", "fsdp.prefetch.", "fsdp.reduce_scatter.", "hsdp.all_reduce",
                     "zero.all_reduce.", "zero.reduce_scatter.",
                     "dp.all_reduce.", "dp.reduce_scatter.", "fsdp1.reduce_scatter.", "fsdp1.d2h_grad_shard.",
                     "h2d.staging.", "fsdp.d2h", "act_offload.d2h.", "act_offload.h2d", "ep.all_to_all", "pp.send", "pp.recv", "tp.all_reduce", "tp.all_gather", "cp.")
    return {
        "communication_events": sum(e["op"].removeprefix("recompute.").startswith(communication)
                                    for e in steady),
        "recompute_events": sum(e["op"].startswith("recompute.") for e in steady),
        "activation_host_bytes": sum(e.get("offloaded_bytes", 0) for e in steady),
    }


def _summary(row):
    result = _execute(row)
    audit = result.framework_profile["audit"]
    peak = max(result.event_table, key=lambda e: e["peak_bytes"])
    trigger = {k: peak[k] for k in ("step", "microbatch", "event_id", "phase", "module", "op",
                                    "resident_bytes", "dynamic_bytes", "by_category_bytes")}
    trigger["rank"] = result.rank
    assumptions = audit["assumptions"]
    unknown = list(dict.fromkeys([*(s for s in result.unknown_items if s not in assumptions), *_pending(audit)]))
    evidence = {k: audit[k] for k in ("candidate", "optimizer_source", "attention_source", "graph_review",
                                      "tile_schedule", "ep_dispatch_bounds", "workspace_coverage") if k in audit}
    if any(key in audit["execution_rules"]["rules"] for key in (
            "methods", "targets", "reduce_owner", "flat_handle", "zero_bucket", "gradient_layout")):
        evidence["execution_rules"] = audit["execution_rules"]
    plan = row.plan
    return dict(rank=result.rank, stage=plan.pp_stage, peak_bytes=peak["peak_bytes"], trigger=trigger,
                physical_device=plan.rank_devices[result.rank] if plan.rank_devices else None,
                tp_rank=plan.tp_rank, cp_rank=plan.cp_rank,
                dp_rank=plan.dp_rank, fsdp_rank=plan.dp_rank % plan.fsdp_size,
                ep_rank=plan.ep_rank,
                nearest_workspace=audit["nearest_workspace"],
                **_event_counts(result, row.plan),
                cold_bytes=result.cold_peak["peak_bytes"], steady_bytes=result.steady_peak["peak_bytes"],
                cpu_memory_bytes=result.static_ledger.cpu_resident_bytes, resident_lower_bound=row.bound,
                assumptions=assumptions, unresolved=unknown,
                evidence=evidence)


def _ep_stress(point):
    """Diagnostic replay using a new local layout, without changing the reviewed plan or cache."""
    rows = []
    assumptions = {}
    for row in point._ranks:
        graph, plan, _, _ = row.inputs
        layout = lower_parallel(graph, replace(plan, ep_routing="upper_bound"))
        result = _summary(replace(row, layout=layout))
        assumptions.update(dict.fromkeys(layout[1]))
        rows.append({k: result[k] for k in ("rank", "physical_device", "ep_rank", "peak_bytes",
                                             "cold_bytes", "steady_bytes", "trigger")} |
                    {"dispatches": result["evidence"].get("ep_dispatch_bounds", {})})
    peak = max(r["peak_bytes"] for r in rows)
    report = dict(status="estimated", purpose="diagnostic", scope="independent_rank_max_received_rows",
                  ranks=rows, peak_bytes=peak, worst_ranks=[r["rank"] for r in rows if r["peak_bytes"] == peak],
                  cold_bytes=max(r["cold_bytes"] for r in rows), steady_bytes=max(r["steady_bytes"] for r in rows),
                  assumptions=list(assumptions))
    budget = point.resolved_config["hardware"]["budget"]["allocated_budget_bytes"]
    if budget is not None:
        report["allocated_headroom_bytes"] = budget - peak
    return report


def predict(context, candidate_config=None, *, include_ep_upper_bound=False):
    """Return a compact JSON-ready summary. Invalid inputs fail, missing implementations have no numeric peak."""
    try:
        point = _point(context, candidate_config)
        result = deepcopy(point._summary) if point._summary else _predict_point(point)
    except UnmodeledConfiguration as exc:
        return dict(status="unresolved", peak_bytes=None, rank_peaks=[], worst_ranks=[], peak_attribution=None,
                    resident_lower_bound=None, cpu_memory_bytes=None, resolved_config=None,
                    assumptions=[], unresolved=[str(exc)])
    plan = point._ranks[0].inputs[1]
    if (include_ep_upper_bound and plan.ep_size > 1 and not plan.ep_dispatch_splits
            and plan.ep_routing != "upper_bound"):
        try:
            result["ep_upper_bound"] = _ep_stress(point)
        except UnmodeledConfiguration as exc:
            result["ep_upper_bound"] = dict(status="unresolved", peak_bytes=None, unresolved=[str(exc)])
    return result


def _predict_point(point):
    rows = [_summary(row) for row in point._ranks]
    worst = max(rows, key=lambda r: r["peak_bytes"])
    cold = max(r["cold_bytes"] for r in rows)
    steady = max(r["steady_bytes"] for r in rows)
    competitors = [dict(r["nearest_workspace"], rank=r["rank"],
                        additional_bytes_to_exceed=worst["peak_bytes"] - r["nearest_workspace"]["event_peak_bytes"] + 1)
                   for r in rows if r["nearest_workspace"]]
    result = dict(point.static, status="estimated", metric_scope="logical_device_allocated_bytes",
                  nearest_workspace=min(competitors, key=lambda r: r["additional_bytes_to_exceed"], default=None),
                  peak_bytes=worst["peak_bytes"], worst_rank=worst["rank"],
                  worst_ranks=[r["rank"] for r in rows if r["peak_bytes"] == worst["peak_bytes"]],
                  steady_worst_ranks=[r["rank"] for r in rows if r["steady_bytes"] == steady],
                  cold_worst_ranks=[r["rank"] for r in rows if r["cold_bytes"] == cold],
                  rank_spread_bytes=worst["peak_bytes"] - min(r["peak_bytes"] for r in rows),
                  rank_peaks=[r["peak_bytes"] for r in rows], peak_attribution=worst["trigger"],
                  cold_bytes=cold, steady_bytes=steady,
                  ranks=rows, assumptions=list(dict.fromkeys(s for r in rows for s in r["assumptions"])),
                  unresolved=list(dict.fromkeys(s for r in rows for s in r["unresolved"])))
    budget = result["resolved_config"]["hardware"]["budget"]["allocated_budget_bytes"]
    if budget is not None:
        result["allocated_headroom_bytes"] = budget - result["peak_bytes"]
    plan = point._ranks[0].inputs[1]
    if plan.ep_size > 1:
        result["ep_routing"] = "explicit" if plan.ep_dispatch_splits else plan.ep_routing or "balanced"
    point._summary.update(deepcopy(result))
    return result
