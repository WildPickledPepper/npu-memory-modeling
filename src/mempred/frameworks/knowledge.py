"""Queryable simulator capabilities, keyed by the same versioned baselines used for execution.

The domains below describe modeled choices, not vendor support guarantees.
Use legal_shards for topology-dependent domains and prepare_candidate for graph validation.
"""
from copy import deepcopy
from ..config import TrainingPlan
from .baselines import STRATEGIES, VERSIONS, get_baseline
from .execution import baseline_layers, compose


def legal_shards(strategy, dp):
    from ..configuration import _strategy_shards
    if type(dp) is not int or dp < 1:
        raise ValueError("dp must be a positive integer")
    return _strategy_shards(strategy, dp)


def _domain(kind, default, **kw):
    return dict(type=kind, default=default, **kw)


def _strategy(rule):
    from ..configuration import _FSDP, _EFSDP
    data = rule.describe()
    framework, strategy = rule.framework, rule.strategy
    fsdp = strategy in _FSDP
    defaults = TrainingPlan()
    axes = {k: _domain("integer", getattr(defaults, k), minimum=1, divides="world_size")
            for k in ("tp_size", "pp_size", "cp_size", "ep_size")}
    axes.update(
        micro_batch=_domain("integer", "graph.B", minimum=1, divides="global_batch / dp"),
        fsdp_size=_domain("integer", "largest legal or inherited", minimum=1, domain="legal_shards"),
        pp_schedule=_domain("enum", None, values=["none", "fill_drain", "1f1b"],
                            fallback="none for one stage, inherited or 1f1b otherwise"),
        pp_cuts=_domain("placement", "auto", values=["auto", "earlier", "later"], alternative="interior offsets"),
        cp_comm_type=_domain("enum", None, values=["all_gather"], alternative="explicit graph program"),
        checkpoint=_domain("selection", "original", values=["original", "all", "none"],
                           alternative="eligible block names or prefix count"),
        flash_attention=_domain("boolean", False), loss_tile_tokens=_domain("integer", 0, minimum=0),
        activation_offload=_domain("boolean", False, requires="checkpointed blocks"))
    constraints = ["world_size divisible by tp_size * cp_size * pp_size",
                   "dp * micro_batch * grad_accum_steps == global_batch",
                   "pp_schedule == none iff pp_size == 1", "ep_size > 1 requires routed expert boundaries",
                   "tp_size > 1 requires parameter partition axes", "cp_size > 1 requires attention layout",
                   "loss tiling requires eligible head and cross entropy",
                   "flash attention requires an equivalent attention subgraph"]
    if fsdp:
        axes["wrap_blocks"] = _domain("integer", 1, minimum=1, excludes=["fixed wrapping", "fixed PP groups", "PEFT"])
        for k in ("reshard_after_forward", "async_reduce_scatter_overlap"):
            axes[k] = _domain("boolean", getattr(defaults, k))
        for k in ("fwd_prefetch", "bwd_prefetch"):
            axes[k] = _domain("integer", getattr(defaults, k), minimum=0)
        if strategy == "fsdp1":
            constraints.append("grad_sync_mode == every_microbatch")
    if fsdp or strategy == "zero3":
        axes["cpu_offload_params"] = _domain("boolean", False)
    if framework == "deepspeed" or fsdp:
        axes["cpu_offload_optimizer"] = _domain("boolean", False, requires=None if framework == "deepspeed"
                                                 else "cpu_offload_params")
    if framework == "deepspeed":
        axes["async_reduce_scatter_overlap"] = _domain("boolean", defaults.async_reduce_scatter_overlap,
                                                       source="zero_optimization.overlap_comm")
    if (framework, strategy) == ("pytorch", "ddp"):
        axes["gradient_as_bucket_view"] = _domain("boolean", None, fallback="trainer or RuntimeSpec")
    if framework == "mindspeed":
        axes["use_fused_rmsnorm"] = _domain("boolean", False, requires="eligible RMSNorm")
    if framework == "fsdpturbo":
        axes[_EFSDP] = _domain("integer", 1, minimum=1, requires="ep_size > 1 for nontrivial sharding")
        constraints.append("ep_size * expert_fully_shard_parallel_size divides stage size")
    else:
        constraints.append("ep_size divides dp and any nontrivial sharding group")
    profile = data["profile"]
    layers = baseline_layers(rule.profile, framework, rule.version, strategy, rule.inherits)
    execution = compose(layers)
    collectives = {
        "none": [], "ddp": ["all_reduce"], "zero1": ["all_reduce"], "zero2": ["reduce_scatter"],
        "hsdp": ["all_gather", "reduce_scatter", "replica_all_reduce"],
        "distributed_optimizer": ["reduce_scatter with sharded buckets", "verify unbucketed schedule"],
    }
    data.update(parameters=axes, constraints=constraints, parallelism=["dp", "tp", "pp", "cp", "ep"],
                derived_parameters=["grad_accum_steps", "pp_stage", "dp_replicas"],
                source_references=profile["source_references"],
                execution=dict(runtime=profile["runtime_spec"], lifecycle=profile["semantics_notes"],
                               implementation=execution["rules"]["runtime"], rule_set=execution,
                               communication=collectives.get(strategy, ["all_gather", "reduce_scatter"]),
                               implicit_backward_window=profile["implicit_backward_window"],
                               eager_sharded_reduction=profile["eager_sharded_reduction"],
                               optimizer="OptimizerRuntime"),
                verification=dict(verified=["profile and placement binding (regression tests)"],
                                  approximate=[data["basis"], "collective overlap and backend workspaces"],
                                  pending=list(rule.review)))
    return data


def framework_capabilities(framework=None, strategy=None, *, version=None, dp=None):
    """Return JSON-ready, caller-owned dictionaries. Omit both names to enumerate all baselines."""
    if framework is None:
        if strategy is not None or version is not None:
            raise ValueError("Specify framework with strategy or version")
        return {name: framework_capabilities(name, dp=dp) for name in STRATEGIES}
    if framework not in STRATEGIES:
        raise ValueError(f"Unknown framework {framework!r}")
    if strategy is None:
        return dict(framework=framework, version=version or VERSIONS[framework],
                    strategies={name: framework_capabilities(framework, name, version=version, dp=dp)
                                for name in STRATEGIES[framework]})
    record = _strategy(get_baseline(framework, strategy, version=version))
    if dp is not None:
        record["parameters"]["fsdp_size"]["values"] = legal_shards(strategy, dp)
    return deepcopy(record)
