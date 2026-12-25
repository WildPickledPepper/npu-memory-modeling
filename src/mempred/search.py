"""Peak-guided search over counterfactual training configurations."""
from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import replace

from .config import TrainingPlan
from .prediction import PredictionContext, prepare_prediction_context, prepare_candidate, predict
from .configuration import (_AXES, _BOOL, _SIZES, _PREFETCH, _FSDP, _INACTIVE_FSDP, _EFSDP,
                            _sharding_changes, _check_group_sizes, candidate_base_plan, registered_overlay,
                            _data_parallel, _positive, checkpoint_names)
from .ir import ModelGraphSpec
from .optimizer import DeferredPeak, InvalidConfiguration, UnmodeledConfiguration, optimize_configurations
from .parallel import cp_policy
from .frameworks.baselines import (ALL_STRATEGIES, default_framework,
                                   describe_baselines, framework_for_plan, get_baseline, source_version)
from .frameworks.knowledge import framework_capabilities, legal_shards
from .hardware import hardware_report, resolve_backend
from .graph_review import review_blockers
from .framework_spec import _digest
from .tiled import has_source_loss


def _divisors(n):
    small = [d for d in range(1, math.isqrt(n) + 1) if n % d == 0]
    return small + [n // d for d in reversed(small) if d * d != n]


def _plan_dict(plan):
    return {k: v for k, v in plan.to_dict().items() if k in TrainingPlan.__dataclass_fields__}


def _independent_optimizer(parameters):
    option = parameters.get("cpu_offload_optimizer")
    return option is not None and not option.get("requires")


def _automatic_space(graph, plan, total, symbolic, allow_offload, strategies, frameworks, catalog):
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
    domains = [rule["parameters"] for f in frameworks for s, rule in catalog[f]["strategies"].items()
               if s in strategies]
    available = set().union(*domains)
    if strategies:
        space["sharding_strategy"] = strategies
        space["framework"] = frameworks
        if "gradient_as_bucket_view" in available:
            space["gradient_as_bucket_view"] = [True, False]
        if any(map(_independent_optimizer, domains)) and (allow_offload or plan.cpu_offload_optimizer):
            space["cpu_offload_optimizer"] = [False, True]
        if "use_fused_rmsnorm" in available and any(
                n.op == "rmsnorm" and n.attrs.get("upcast_dtype") == "fp32" for n in nodes):
            space["use_fused_rmsnorm"] = [False, True]
    fsdp = "reshard_after_forward" in available if strategies else plan.sharding_strategy in ("fsdp2", "hsdp")
    if fsdp:
        space.update(fsdp_size=divisors, reshard_after_forward=[True, False],
                     fwd_prefetch=[plan.fwd_prefetch, 0, 1], bwd_prefetch=[plan.effective_bwd_prefetch, 0, 1],
                     async_reduce_scatter_overlap=[True, False])
        if len(eligible) > 1 and not plan.wrap_units and not plan.pp_stage_groups and plan.trainable_scope == "full":
            space["wrap_blocks"] = [1, 2]
    if (allow_offload or plan.cpu_offload_params) and ("cpu_offload_params" in available or (not strategies and (fsdp or plan.cpu_offload_params))):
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
    for field, fixed in (("ep_size", plan.ep_expert_counts or plan.ep_dispatch_splits),
                         ("cp_size", plan.cp_lengths), ("tp_size", plan.tp_splits)):
        if fixed:
            space[field] = [getattr(plan, field)]
    if _EFSDP in available and any(ep > 1 for ep in space.get("ep_size", ())):
        space[_EFSDP] = [d for d in divisors if any(
            plan.world_size % (ep * d) == 0 for ep in space["ep_size"] if ep > 1)]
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


def _fit_strategy(candidate, axes, dp, catalog):
    """Link a strategy edit to its dependent axes without leaving the declared space."""
    strategy = candidate["sharding_strategy"]
    framework = candidate.get("framework", default_framework(strategy))
    rule = catalog[framework]["strategies"].get(strategy)
    if not rule:
        return False
    parameters = rule["parameters"]
    sizes = legal_shards(strategy, dp)
    if "fsdp_size" in axes:
        sizes = [s for s in sizes if s in axes["fsdp_size"]]
    if not sizes:
        return False
    if "fsdp_size" in axes and candidate["fsdp_size"] not in sizes:
        candidate["fsdp_size"] = sizes[-1]
    neutral = {**_INACTIVE_FSDP, "cpu_offload_params": False, "gradient_as_bucket_view": True,
               "use_fused_rmsnorm": False, _EFSDP: 1}
    candidate.update({k: v for k, v in neutral.items() if k in axes and k not in parameters})
    if "cpu_offload_optimizer" in axes and not _independent_optimizer(parameters):
        candidate["cpu_offload_optimizer"] = False
    if _EFSDP in axes and candidate.get("ep_size") == 1:
        candidate[_EFSDP] = 1
    return all(v in axes[k] for k, v in candidate.items())


def _edits(axes, choice, seed, catalog):
    families = axes.get("framework", (None,)) if seed else (choice.get("framework"),)
    for framework in families:
        strategies = axes.get("sharding_strategy", ())
        for strategy in catalog[framework]["strategies"] if framework else strategies:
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


def _linked_neighbors(axes, keys, choice, plan, total, catalog, *, seed=False):
    """Seed compatible topology changes that cannot be reached by one legal edit."""
    for axis, edit in _edits(axes, choice, seed, catalog):
        candidate = {**choice, **edit}
        width = math.prod(candidate.get(k, getattr(plan, k)) for k in ("tp_size", "cp_size", "pp_size"))
        if plan.world_size % width:
            continue
        dp = plan.world_size // width
        if total % dp:
            continue
        if "sharding_strategy" in axes:
            if not _fit_strategy(candidate, axes, dp, catalog):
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
        if candidate != choice and all(v in axes[k] for k, v in candidate.items()):
            yield axis, tuple(axes[k].index(candidate[k]) for k in keys)


def _axes(graph, plan, space, batch, total, symbolic, strategies, frameworks, catalog):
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
        if not isinstance(names, list) or not names or any(not isinstance(f, str) or f not in catalog for f in names):
            raise ValueError(f"framework requires a nonempty list from {list(catalog)}")
        if "sharding_strategy" not in space:
            space = {**space, "sharding_strategy": [s for f in names for s in catalog[f]["strategies"]]}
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
            if key == "loss_tile_tokens" and v != "source" and (type(v) is not int or v < 0):
                raise ValueError("loss_tile_tokens requires 'source', zero (input graph) or positive tile sizes")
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
        if key == "loss_tile_tokens" and "source" in normalized:
            initial[key] = "source"
        initial["framework"] = framework_for_plan(plan)
        initial["use_fused_rmsnorm"] = False
        initial[_EFSDP] = 1
        preferred = initial[key] if key in initial else getattr(plan, key)
        axes[key] = sorted(normalized, key=lambda v: v != preferred)
    return axes


def _evaluate(point, host):
    """Adapt the public prediction summary to the optimizer's ranking and feedback fields."""
    result = predict(point)
    if result["status"] == "unresolved":
        raise UnmodeledConfiguration("; ".join(result["unresolved"]))
    ranks = result["ranks"]
    reviews = {str(r["rank"]): r["evidence"]["graph_review"] for r in ranks
               if "graph_review" in r["evidence"]}
    blocked = {rank: reasons for rank, review in reviews.items() if (reasons := review_blockers(review))}
    return {
        "recommendation_eligible": not blocked, "review_blockers": blocked,
        "review_status": {rank: review.get("status") for rank, review in reviews.items()},
        "peak_bytes": result["peak_bytes"], "worst_rank": result["worst_rank"],
        "worst_ranks": result["worst_ranks"], "rank_spread_bytes": result["rank_spread_bytes"],
        "steady_worst_ranks": result["steady_worst_ranks"], "cold_worst_ranks": result["cold_worst_ranks"],
        "rank_devices": [r["physical_device"] for r in ranks],
        "nearest_workspace": result["nearest_workspace"],
        "trigger": result["peak_attribution"], "rank_peaks_bytes": result["rank_peaks"],
        "cold_bytes": result["cold_bytes"], "steady_bytes": result["steady_bytes"],
        "rank_sweeps": len(ranks), "cpu_resident_bytes_per_rank_max": result["cpu_memory_bytes"],
        "host_budget_used_bytes": host + sum(r["activation_host_bytes"] for r in ranks),
        "cost_proxy": {k: max(r[k] for r in ranks) for k in ("communication_events", "recompute_events")},
        "unknown_items": list(dict.fromkeys(result["assumptions"] + result["unresolved"])),
        "prediction_assumptions": result["assumptions"], "prediction_pending": result["unresolved"],
        "source_events": {str(r["rank"]): {k: v for k, v in r["evidence"].items() if k != "candidate"}
                          for r in ranks if r["evidence"].keys() - {"candidate"}},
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
        if "sharding_strategy" in choice:
            target = choice.get("framework") or default_framework(choice["sharding_strategy"])
            plan = candidate_base_plan(plan, choice, target)
        shard = _sharding_changes(plan, choice, dp).get("fsdp_size", plan.fsdp_size)
        _check_group_sizes(plan, choice, dp, shard)
    except ValueError as exc:
        return str(exc)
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
        "gradient_as_bucket_view": ("gradient", "grad_buffer", "full_grad"),
        "fsdp_size": state,
        "pp_size": state + active,
        "ep_size": state + gathered,
        _EFSDP: state,
        "reshard_after_forward": gathered,
        "fwd_prefetch": gathered,
        "bwd_prefetch": gathered,
    }
    if key == "checkpoint":
        direction = len(new) > len(old)
    elif key == "loss_tile_tokens":
        if "source" in (old, new):
            # Vocabulary tiles and token tiles have no common width scale.
            return row["peak_bytes"], 0
        direction = new > 0 and (old == 0 or new < old)
    elif key in ("pp_cuts", "pp_schedule", "cp_comm_type", "sharding_strategy"):
        direction = True
    elif key in _PREFETCH or key in ("micro_batch", "async_reduce_scatter_overlap", "wrap_blocks"):
        direction = new < old
    else:
        direction = new > old
    exposed = sum(cats.get(c, 0) for c in targets[key]) if direction else 0
    saving = exposed
    if exposed and key in ("tp_size", "cp_size", "pp_size", "ep_size", "fsdp_size", _EFSDP):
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
                          resume_from=None, stop_on_unresolved=False, context_id=None,
                          facts=None, evidence_root=None, framework_sources=None, training_requirements=None,
                          source_lookup=None, framework_spec=None, hardware_profile=None,
                          source_context=None, review_dir=None, review_responses=None):
    """Minimize the largest per-rank allocated peak in a finite space, without training."""
    _positive("top_k", top_k)
    if review_responses is not None and review_dir is None:
        raise ValueError("Review responses require a review directory")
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
    if isinstance(model_graph, PredictionContext):
        if any(v is not None for v in (plan, facts, evidence_root, framework_sources, training_requirements,
                                       source_lookup, framework_spec, framework_factory, hardware_profile)):
            raise ValueError("Supply prediction inputs in the context only")
        ctx = model_graph
        ctx.check()
        if global_batch is not None and ctx.global_batch not in (None, global_batch):
            raise ValueError("global_batch conflicts with prediction context")
        if global_batch is not None and ctx.global_batch is None:
            updated = prepare_prediction_context(
                ctx.graph, ctx.plan, global_batch=global_batch, facts=ctx.facts, evidence_root=ctx.evidence_root,
                framework_sources=ctx.framework_sources, training_requirements=ctx.training_requirements,
                source_lookup=ctx.source_lookup, framework_factory=ctx.framework_factory, framework_spec=ctx.framework_spec)
            ctx = replace(updated, model_files=ctx.model_files, source_recipe=ctx.source_recipe)
    else:
        fixed = training_requirements or {}
        if plan is None:
            from .facts import apply_facts
            if cards is None:
                inferred = (facts or {}).get("locked", {}).get("world_size", {}).get("value")
                cards = fixed.get("world_size", inferred)
            _positive("cards", cards)
            plan = {k: v for k, v in fixed.items() if k in TrainingPlan.__dataclass_fields__}
            plan["world_size"] = cards
            if facts:
                plan = apply_facts(plan, facts)
            if "sharding_strategy" not in plan:
                plan.setdefault("framework_profile", "pytorch_2.10_fsdp2")
                parallel = math.prod(_positive(k, plan.get(k, 1)) for k in ("tp_size", "cp_size", "pp_size"))
                plan.setdefault("fsdp_size", cards // parallel)
            assumptions.append("Missing starting plan fields use training defaults. See base_plan.")
        ctx = prepare_prediction_context(model_graph, plan, facts=facts, evidence_root=evidence_root,
                                         framework_sources=framework_sources, training_requirements=fixed,
                                         global_batch=global_batch, framework_factory=framework_factory,
                                         framework_spec=framework_spec, source_lookup=source_lookup,
                                         hardware_profile=hardware_profile)
    if source_context is not None:
        source_context.check()
        if {**source_context.graph, "dims": ctx.graph.get("dims", {})} != ctx.graph:
            raise ValueError("Model source signature differs from the resolved workload")
        ctx = replace(ctx, model_files=source_context.model_files, source_recipe=source_context.source_recipe)
    if review_dir is not None and ctx.model_files and not ctx.facts:
        from .facts import extract_facts
        sources = [path.relative_to(ctx.evidence_root).as_posix() for path, _ in ctx.model_files]
        ctx = replace(ctx, facts=extract_facts(ctx.evidence_root, sources=sources), _cache={}, _traces={})
    raw, plan, global_batch = ctx.graph, ctx.plan, ctx.global_batch
    device = hardware_report(resolve_backend(plan, ctx.facts), capacity_bytes)
    capacity_bytes = device["budget"]["allocated_budget_bytes"]
    assumptions.extend(device["assumptions"])
    capabilities = dict(capabilities)
    for key, supported in device["operator_support"].items():
        if not supported:
            if key in capabilities and not any(v is False for v in capabilities[key]):
                raise ValueError(f"Target capability {key} conflicts with hardware profile")
            capabilities[key] = [False]
    framework_factory, framework_spec = ctx.framework_factory, ctx.framework_spec
    if cards is not None and plan.world_size != cards:
        raise ValueError("cards conflicts with plan.world_size")
    if plan.inference_only or plan.num_steps < 2:
        raise ValueError("Search requires training with at least two simulated steps")
    if plan.framework_profile.startswith("custom") and not framework_factory and not framework_spec and plan.runtime_spec is None:
        raise ValueError("Custom training requires a runtime_spec or a framework_factory")
    graph = ModelGraphSpec.from_dict(raw)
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
    catalog = framework_capabilities()
    for family in catalog:
        report = ctx.facts if family == framework_for_plan(plan) else ctx.framework_sources.get(family)
        version = source_version(family, report)
        if version:
            try:
                catalog[family] = framework_capabilities(family, version=version)
            except ValueError:
                assumptions.append(f"Unregistered {family} {version}. Strategy changes require source review.")
    registered = registered_overlay(plan)
    fixed_runtime = (framework_factory is not None or framework_spec is not None or
                     (not registered and (plan.runtime_spec is not None or plan.framework_profile.startswith("custom"))))
    strategies = []
    frameworks = []
    if (automatic or space is None) and not fixed_runtime and plan.world_size > 1:
        allowed = capabilities.get("sharding_strategy", ALL_STRATEGIES)
        frameworks = [f for f in catalog if f in capabilities.get("framework", catalog)
                      and f == ctx.training_requirements.get("framework", f)]
        strategies = [s for s in ALL_STRATEGIES if s in allowed and s == ctx.training_requirements.get("sharding_strategy", s)
                      and any(s in catalog[f]["strategies"] for f in frameworks)
                      and (legal_shards(s, plan.world_size if automatic else dp) or (automatic and legal_shards(s, 1)))]
        frameworks = [f for f in frameworks if set(strategies).intersection(catalog[f]["strategies"])]
        if not strategies:
            raise ValueError("No supported framework and sharding_strategy for the requested topology")
    if automatic:
        if budget is None:
            budget = 32
            assumptions.append("Automatic search defaults to 32 successful simulations. Set budget explicitly to change it.")
        space = _automatic_space(graph, plan, total, symbolic, allow_offload, strategies, frameworks, catalog)
        # Omission selects the target trainer's loss. Zero explicitly keeps
        # the input graph. Keep both when a trainer selects a different path.
        source_families = set()
        if "loss_tile_tokens" in space:
            original = framework_for_plan(plan)
            for name in frameworks or [original]:
                evidence = ctx.facts if name == original else ctx.framework_sources.get(name)
                if has_source_loss(evidence, ctx.evidence_root):
                    source_families.add(name)
            if source_families or "source" in capabilities.get("loss_tile_tokens", ()):
                space["loss_tile_tokens"].insert(0, "source")
        assumptions.append("Automatic exploration uses graph structure and assumed implementation variants. "
                           "Only a completed run ranks the entire declared space.")
        for key, allowed in capabilities.items():
            if key in space and key != "checkpoint":
                space[key] = [v for v in space[key] if v in allowed]
    elif allow_offload:
        raise ValueError("allow_offload requires automatic search. For explicit spaces list the offload axes.")
    axes = _axes(graph, plan, space, batch, total, symbolic, strategies, frameworks, catalog)
    pins = {}
    baselines = {}
    if "sharding_strategy" in axes:
        if fixed_runtime:
            raise ValueError("Cannot switch sharding_strategy with a fixed custom runtime or framework_factory")
        selected = axes.get("framework", [default_framework(s) for s in axes["sharding_strategy"]])
        pins = {f: catalog[f]["version"] for f in selected}
        baselines = describe_baselines(pins, axes["sharding_strategy"])
        assumptions.append("Fixed framework search targets: " + ", ".join(f"{f} {v}" for f, v in pins.items())
                           + ". Presets approximate release behavior. Target support is unverified.")
        assumptions.extend(dict.fromkeys(note for f in pins for s, rule in catalog[f]["strategies"].items()
                                         if s in axes["sharding_strategy"] for note in rule["verification"]["pending"]))
    elif framework_factory is None and framework_spec is None:
        assumptions.append(f"Using {plan.framework_profile} runtime rules without a source-verified event program.")
    if plan.op_workspace_bytes == 0:
        assumptions.append("No extra plan-level op_workspace_bytes. Operator-specific graph allocations still apply.")
    if "ep_size" in axes or plan.ep_size > 1:
        assumptions.append("Expert parallelism uses declared expert counts or equal partitions within DP. "
                           "FSDPTurbo uses a separate expert mesh per stage without a dense TP divisor.")
        if plan.ep_routing == "upper_bound":
            assumptions.append("For EP > 1, rank configurations by independently maximizing received rows "
                               "on each rank. Unknown kernel and allocator overheads remain outside the estimate.")
    if "pp_size" in axes and "pp_schedule" not in axes and plan.pp_schedule == "none":
        assumptions.append("New pipeline stages use 1F1B with contiguous placement.")
    if "micro_batch" in axes and len(axes["micro_batch"]) > 1:
        assumptions.append("Batch-dependent graph dimensions use symbolic B; fixed numeric shapes stay fixed.")
    if any(any(axes.get(k, [getattr(plan, k)])) for k in
           ("cpu_offload_params", "cpu_offload_optimizer", "activation_offload")):
        assumptions.append("CPU offload is permitted. Host capacity, transfer time and throughput are not optimized.")
    if capacity_bytes is not None:
        assumptions.append("Capacity is an allocated budget. Check external usage not covered by the hardware profile.")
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
    inherit_loss = "source" in axes.get("loss_tile_tokens", ())
    if inherit_loss:
        assumptions.append("The source option omits loss_tile_tokens and uses the target trainer's loss. "
                           "Zero keeps the input graph. Positive values are token tiles.")
    if global_batch is None:
        assumptions.append(f"Global batch inferred from starting microbatch, DP and accumulation: {total}.")
    if "sharding_strategy" not in axes and set(axes) & {"tp_size", "cp_size", "pp_size"}:
        assumptions.append("Changing model parallelism also changes DP and accumulation. When omitted, "
                           "the FSDP shard size is the GCD of the original group size and new DP.")
    reviewed = {}
    batch_info = {}

    def candidate_context(choice):
        return reviewed.get(_digest(choice), ctx) if reviewed else ctx

    def score(choice):
        micro = choice.get("micro_batch", batch)
        try:
            point = prepare_candidate(candidate_context(choice), choice)
            static = point.static
            local = point.plan
            policy = cp_policy(point.graph, local)
            framework = point.framework
            settings = {**_plan_dict(local), **choice, "framework": framework, "micro_batch": micro,
                        "checkpoint": static["resolved_config"]["checkpoint"],
                        "cpu_offload_optimizer": local.effective_cpu_offload_optimizer,
                        "bwd_prefetch": local.effective_bwd_prefetch}
            settings["cp_comm_type"] = policy["cp_comm_type"]
            for k, allowed in capabilities.items():
                if k == "cp_comm_type" and local.cp_size == 1:
                    continue
                value = settings.get(k, {"loss_tile_tokens": "source" if inherit_loss else 0,
                                         "wrap_blocks": 1, "pp_cuts": (),
                                         "flash_attention": False, "use_fused_rmsnorm": False}.get(k))
                if isinstance(value, tuple):
                    value = list(value)
                if not any(type(a) is type(value) and a == value for a in allowed):
                    raise ValueError(f"Unsupported by target: {k}={value}")
            offload = local.effective_cpu_offload_optimizer or local.activation_offload
            host = sum(static["rank_cpu_bytes"])
            if local.cpu_offload_params:
                host += sum(static["rank_gradient_capacity_bytes"])
            metadata = dict(micro_batch=micro, grad_accum_steps=local.grad_accum_steps,
                            framework=framework, framework_version=static["resolved_config"]["version"],
                            sharding_strategy=choice.get("sharding_strategy", local.sharding_strategy),
                            framework_profile=local.framework_profile,
                            fsdp_size=local.fsdp_size, reshard_after_forward=local.reshard_after_forward,
                            dp_size=_data_parallel(local), uses_offload=offload, host_static_budget_bytes=host)
            metadata["cp_policy"] = policy
            metadata["graph_rebuilt"] = static["resolved_config"]["graph_rebuilt"]
            metadata["tile_schedule"] = static["resolved_config"]["tile_schedule"]
            metadata["loss_mode"] = ("vocabulary" if metadata["tile_schedule"] else
                                     "tokens" if choice.get("loss_tile_tokens") else "input_graph")
            if pins:
                metadata["framework_baseline"] = get_baseline(
                    framework, metadata["sharding_strategy"], version=pins[framework]).key
                rule = catalog[framework]["strategies"][metadata["sharding_strategy"]]
                if "fsdp_implementation" in rule:
                    metadata[framework] = dict(
                        fsdp_implementation=rule["fsdp_implementation"], fully_shard_parallel_size=local.fsdp_size,
                        expert_parallel_size=local.ep_size, expert_fully_shard_parallel_size=choice.get(_EFSDP, 1),
                        fsdp_mesh_ndim=local.fsdp_mesh_ndim, cpu_offload=local.cpu_offload_params,
                        num_to_forward_prefetch=local.fwd_prefetch, num_to_backward_prefetch=local.effective_bwd_prefetch)
            metadata.update(lower_bound_bytes=point.resident_lower_bound,
                            hardware=static["resolved_config"]["backend"].get("hardware"),
                            rank_lower_bounds=static["rank_lower_bounds"],
                            rank_cpu_bytes=static["rank_cpu_bytes"],
                            overrides=static["resolved_config"]["overrides"])
            if host_capacity_bytes is not None and host > host_capacity_bytes:
                raise ValueError("Host budget exceeded by states and offloaded gradients")
        except UnmodeledConfiguration:
            raise
        except ValueError as exc:
            # Invalid candidates are local. Changed evidence invalidates the whole search.
            ctx.check(ctx.framework_sources.get(choice.get("framework")))
            raise InvalidConfiguration(str(exc)) from exc

        def simulate():
            try:
                row = _evaluate(point, host)
                if review_dir is not None:
                    for rank, status in row["review_status"].items():
                        if status == "draft":
                            row["review_blockers"][rank] = ["draft"]
                            row["recommendation_eligible"] = False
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
                ctx.check(ctx.framework_sources.get(point.framework))
                raise InvalidConfiguration(str(exc)) from exc

        return DeferredPeak(metadata, simulate)

    keys = list(axes)
    initial = (0,) * len(keys)
    seeds = []
    linked = None
    if automatic or "sharding_strategy" in axes:
        def linked(choice):
            return _linked_neighbors(axes, keys, choice, plan, total, catalog)

        origin = {k: axes[k][0] for k in keys}
        covered = set()
        if "framework" in axes and _topology_check(origin, plan, total, batch) is True:
            covered.add(origin["framework"])
        seeded = set()
        trials = [initial]
        for axis, neighbor in _linked_neighbors(axes, keys, origin, plan, total, catalog, seed=True):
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
                rule = catalog[family]["strategies"].get(strategy)
                if not rule:
                    continue
                params = rule["parameters"]
                if _EFSDP in params and _EFSDP in axes:
                    base_trial = {k: axes[k][i] for k, i in zip(keys, trial)}
                    for ep in axes["ep_size"]:
                        if ep == 1:
                            continue
                        for shards in reversed(axes[_EFSDP]):
                            candidate = {**base_trial, "ep_size": ep, _EFSDP: shards}
                            if _topology_check(candidate, plan, total, batch) is True:
                                seeds.append(("ep_size", tuple(axes[k].index(candidate[k]) for k in keys), 2))
                                break
                options = [k for k in ("use_fused_rmsnorm", "gradient_as_bucket_view") if k in params]
                if _independent_optimizer(params):
                    options.append("cpu_offload_optimizer")
                if "cpu_offload_params" in params:
                    options.append("cpu_offload_params")
                for key in options:
                    if (family, key) in seeded or len(axes.get(key, ())) < 2:
                        continue
                    j = keys.index(key)
                    point = trial[:j] + (1 - trial[j],) + trial[j+1:]
                    candidate = {k: axes[k][i] for k, i in zip(keys, point)}
                    if _topology_check(candidate, plan, total, batch) is True:
                        # Try implementation and offload options within the base quota.
                        seeds.append((key, point, 3 if key == "gradient_as_bucket_view" else 2))
                        seeded.add((family, key))
        # Seed alternative operator implementations even when the starting
        # peak occurs outside the loss / attention region.
        for key in ("cpu_offload_params", "flash_attention", "loss_tile_tokens"):
            if automatic and len(axes.get(key, ())) > 1:
                j = keys.index(key)
                seeds.append((key, initial[:j] + (1,) + initial[j+1:], 0 if key == "cpu_offload_params" else 2))
        # FSDP1 exposes both FULL_SHARD and SHARD_GRAD_OP through reshard_after_forward.
        if "fsdp1" in axes.get("sharding_strategy", ()) and len(axes.get("reshard_after_forward", ())) > 1:
            other = {**origin, "sharding_strategy": "fsdp1", "reshard_after_forward": axes["reshard_after_forward"][1]}
            if "framework" in axes:
                other["framework"] = default_framework("fsdp1")
            width = math.prod(other.get(k, getattr(plan, k)) for k in ("tp_size", "cp_size", "pp_size"))
            if plan.world_size % width == 0 and _fit_strategy(other, axes, plan.world_size // width, catalog):
                seeds.append(("reshard_after_forward", tuple(axes[k].index(other[k]) for k in keys), 2))

    layers = len(checkpoint_names(graph, "all"))

    def priority(row, key, old, new):
        prior, weight = _priority(row, key, old, new, layers=layers)
        # Reserve priorities 0..3 for the baseline and initial coverage trials.
        return max(4, prior), weight

    def screen(choice):
        if (automatic and inherit_loss and 0 in axes["loss_tile_tokens"]
                and choice.get("loss_tile_tokens") == 0 and choice.get("framework", original) not in source_families):
            return "Source and input graph use the same loss on this framework"
        for key, supported in device["operator_support"].items():
            if not supported and choice.get(key):
                return f"Hardware profile disables {key}"
        # Parameter offload already includes optimizer offload. Keep one
        # representative in auto mode, respecting any fixed capability.
        if (automatic and choice.get("cpu_offload_params") and choice.get("cpu_offload_optimizer")
                and False in axes["cpu_offload_optimizer"]):
            return "Equivalent optimizer offload already implied by parameter offload"
        return _topology_check(choice, plan, total, batch)

    if resume_from is not None and framework_factory and context_id is None:
        raise ValueError("Supply a stable context_id when resuming with a custom framework_factory")
    def review_pending(history, ids):
        from .search_review import review_frontier
        contexts, info = review_frontier(ctx, dict(history=history, review_required_ids=ids),
                                         review_dir, review_responses)
        reviewed.update(contexts)
        batch_info.update(info)
        updates = {}
        for index in info["approved_ids"]:
            trial = score(history[index]["choice"])
            checked = trial.simulate()
            if checked["rank_peaks_bytes"] != history[index]["rank_peaks_bytes"]:
                raise ValueError("Rank predictions changed after review. Recheck the search inputs.")
            updates[index] = checked
        return updates

    context = ["shared-prediction-v4", ctx.fingerprint(), [digest for _, digest in ctx.model_files],
               host_capacity_bytes, capabilities, device, automatic, pins, baselines, [catalog[f] for f in pins],
               framework_factory is not None, context_id]
    report = optimize_configurations(
        {}, axes, score, budget=budget, capacity_bytes=capacity_bytes, top_k=top_k, prune=prune,
        attempt_limit=max(128, 16 * budget) if automatic else None, priority_fn=priority, linked=linked, seeds=seeds,
        is_valid=screen, omit_values={"loss_tile_tokens": "source"} if inherit_loss else None,
        group_by="framework" if pins else None,
        partition_by="framework" if len(axes.get("framework", ())) > 1 else None,
        review_pending=review_pending if review_dir is not None else None,
        resume_from=resume_from, stop_on_unresolved=stop_on_unresolved, context_id=context)
    if review_dir is not None:
        report["review_batch"] = batch_info
    if "allocation" in report:
        report["framework_allocation"] = report.pop("allocation")
    report["review_required"] = len(report["review_required_ids"])
    report["screening_only"] = any(r.get("recommendation_eligible") and "draft" in r["review_status"].values()
                                   for r in report["history"])
    report.update({
        "prediction_context_sha256": ctx.fingerprint(), "training_requirements": deepcopy(ctx.training_requirements),
        "hardware": device,
        "evidence_files": {"base": dict((ctx.facts or {}).get("files", {})),
                           "frameworks": {k: dict(v["files"]) for k, v in ctx.framework_sources.items()}},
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
        point = prepare_candidate(candidate_context(solution["choice"]), solution["choice"])
        resolved = point.resolved_config
        exported = _plan_dict(point.plan)
        if resolved["backend"]:
            exported["backend"] = resolved["backend"]
        solution.update(plan=exported, graph=point.graph.to_dict(), resolved_config=resolved)
    # This also covers a resumed run which needed no new simulations.
    ctx.check()
    for family in pins:
        if family in ctx.framework_sources:
            ctx.check(ctx.framework_sources[family])
    return report
