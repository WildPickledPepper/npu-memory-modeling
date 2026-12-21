"""Reusable framework rules. No model, rank, workload sizes or measured peaks."""
from dataclasses import dataclass, replace

from ..runtime_spec import RuntimeSpec
from .registry import get_framework_profile


_PROFILES = {
    "ddp": "pytorch_2.x_ddp",
    "fsdp1": "pytorch_2.10_fsdp1",
    "fsdp2": "pytorch_2.10_fsdp2",
    "hsdp": "pytorch_2.10_fsdp2",
    "zero1": "deepspeed_zero1",
    "zero2": "deepspeed_zero2",
    "zero3": "deepspeed_zero3",
    "none": "pytorch_2.x_single",
}


def default_framework(strategy):
    # Preserve strategy-only requests, including PyTorch DDP.
    return next(f for f, options in STRATEGIES.items() if strategy in options)


def framework_for_plan(plan):
    if plan.runtime_spec and plan.runtime_spec.framework == "fsdpturbo":
        return "fsdpturbo"
    if plan.framework_profile.startswith("pytorch_"):
        return "pytorch"
    if plan.framework_profile.startswith("deepspeed_"):
        return "deepspeed"
    return plan.runtime_spec.framework if plan.runtime_spec else "custom"


@dataclass(frozen=True)
class FrameworkBaseline:
    framework: str
    version: str
    strategy: str
    profile: str
    placement: str
    overlay: RuntimeSpec | None
    review: tuple[str, ...]
    inherits: str | None = None
    main_grad_from_reduction: bool = False

    @property
    def key(self):
        return f"{self.framework}@{self.version}/{self.strategy}"

    def bind(self, plan):
        """Resolve workload-specific defaults anew, even on a repeated lookup."""
        fields = dict(framework_profile=self.profile, sharding_strategy=self.placement, runtime_spec=self.overlay)
        if self.main_grad_from_reduction:
            fields["main_grad_dtype"] = plan.main_grad_dtype or plan.reduce_dtype
        return fields

    def describe(self):
        """Snapshot the actual preset as well as the version targeted by the planner."""
        profile = get_framework_profile(self.profile, self.overlay)
        snapshot = {
            "framework": self.framework, "version": self.version, "strategy": self.strategy,
            "placement": self.placement, "inherits": self.inherits,
            "basis": "inherited_approximation" if self.inherits else "preset",
            "main_grad_from_reduction_if_unset": self.main_grad_from_reduction,
            "profile": profile.to_dict(), "review": list(self.review),
        }
        if self.framework == "fsdpturbo":
            snapshot.update(source_tag="v26.2.0", source_commit=_TURBO_COMMIT,
                            fsdp_implementation="native", fsdp_mesh_ndim=2,
                            expert_param_dtype="bf16", expert_reduce_dtype="fp32")
        return snapshot


def _preset(framework, version, strategy):
    profile = _PROFILES[strategy]
    overlay = None if get_framework_profile(profile).version == version else RuntimeSpec(version=version)
    review = {
        "ddp": "Check bucket layout and gradient_as_bucket_view in the trainer.",
        "none": "Check eager execution and optimizer implementation.",
        "fsdp1": "Check FlatParameter boundaries, root retention and reshard_after_forward.",
        "fsdp2": "Check wrapping, prefetch and reshard_after_forward.",
        "hsdp": "Check replica mesh and reduction schedule.",
    }
    check = review.get(strategy, "Check ZeRO bucket alignment, offload and optimizer step timing.")
    return FrameworkBaseline(framework, version, strategy, profile, strategy, overlay, (check,))


_TURBO_COMMIT = "89ac6ef663e05e325d49f5bdc126fd6602269c1f"


def _fsdpturbo(base):
    # 0.1.0 identifies the wheel, not the product revision.
    root = f"https://gitcode.com/Ascend/FSDPTurbo/blob/{_TURBO_COMMIT}/fsdp_turbo/"
    refs = tuple(root + path for path in (
        "fsdp_turbo.py", "fsdp_turbo_config.py", "distributed/parallel_state.py",
        "distributed/fully_shard_parallel/fully_shard_parallel.py",
        "distributed/expert_parallel/expert_fully_shard_parallel.py",
    ))
    spec = RuntimeSpec(framework="fsdpturbo", version="0.1.0",
                       source_references=get_framework_profile(base.profile).source_references + refs,
                       semantics_notes="FSDPTurbo v26.2.0 native PyTorch 2.10 FSDP2. "
                       "Unflattened dp_fsdp mesh and separate edp_efsdp expert mesh.")
    return replace(base, framework=spec.framework, version=spec.version, overlay=spec,
                   inherits=base.key, review=base.review + (
                       "Verify apply_modules, expert hook matches and prefetch order. "
                       "Custom FSDP and low-precision all-gather are outside this preset.",))


def _mcore(strategy):
    framework = "megatron_core"
    version = "0.12.1"
    distributed = strategy == "distributed_optimizer"
    profile = f"custom:{framework}_{strategy}"
    source = f"https://github.com/NVIDIA/Megatron-LM/blob/core_v{version}/megatron/core/"
    refs = (source + "distributed/param_and_grad_buffer.py", source + "optimizer/distrib_optimizer.py")
    spec = RuntimeSpec(
        profile_id=profile, framework=framework, version=version, source_references=refs,
        param_shard_mode="replicated", grad_shard_mode="replicated",
        opt_shard_mode="fsdp" if distributed else "replicated", persistent_grad_buffer=True,
        semantics_notes="MCore 0.12.1 storage approximation at workload precision. Without explicit "
                        "bucket geometry, use per-parameter padding. Verify vendor patches.",
    )
    return FrameworkBaseline(framework, version, strategy, profile, "custom" if distributed else "ddp", spec,
                             ("Check main gradient precision, flat bucket offsets and collective timing.",),
                             main_grad_from_reduction=True)


def _mindspeed(base):
    if base.version != "0.12.1":
        raise ValueError("MindSpeed 26.1.0_core_r0.12.1 needs the MCore 0.12.1 baseline")
    version = "26.1.0_core_r0.12.1"
    profile = f"custom:mindspeed_{base.strategy}"
    source = f"https://github.com/Ascend/MindSpeed/blob/{version}/mindspeed/core/fusions/fused_rms_norm.py"
    spec = replace(base.overlay, profile_id=profile, framework="mindspeed", version=version,
                   source_references=base.overlay.source_references + (source,))
    return replace(base, framework="mindspeed", version=version, profile=profile, overlay=spec,
                   inherits=base.key, review=base.review + (
                       "Verify MindSpeed patches before reusing MCore storage rules.",
                       "For use_fused_rmsnorm check epsilon, numerical equivalence and kernel workspace.",
                   ))


# Keep available rules separate from the version selected for a search.
_MCORE = tuple(_mcore(s) for s in ("distributed_optimizer", "ddp"))
_PYTORCH = tuple(_preset("pytorch", "2.10", s) for s in ("fsdp2", "fsdp1", "hsdp", "ddp", "none"))
_RULES = (
    *_PYTORCH,
    *(_preset("deepspeed", "0.19.9", s) for s in ("zero1", "zero2", "zero3")),
    *_MCORE,
    *(_mindspeed(base) for base in _MCORE),
    *(_fsdpturbo(base) for base in _PYTORCH if base.strategy in ("fsdp2", "hsdp")),
)
_BASELINES = {(r.framework, r.version, r.strategy): r for r in _RULES}
# Keep the default search pin unchanged. The newer implementation is selected
# by an indexed source contract or an explicit version query.
for _strategy in ("zero1", "zero2", "zero3"):
    _baseline = _preset("deepspeed", "0.20.3", _strategy)
    _BASELINES[("deepspeed", "0.20.3", _strategy)] = replace(
        _baseline, inherits=f"deepspeed@0.19.9/{_strategy}",
        review=_baseline.review + ("Check indexed contiguous-gradient bucket allocation and cleanup.",))
VERSIONS = {r.framework: r.version for r in _RULES}
STRATEGIES = {f: tuple(r.strategy for r in _RULES if (r.framework, r.version) == (f, v))
              for f, v in VERSIONS.items()}
ALL_STRATEGIES = tuple(dict.fromkeys(s for group in STRATEGIES.values() for s in group))


def get_baseline(framework, strategy, *, version=None):
    if not isinstance(framework, str) or strategy not in STRATEGIES.get(framework, ()):
        raise ValueError(f"Unsupported framework and sharding_strategy: {framework!r}, {strategy!r}")
    target = VERSIONS[framework] if version is None else version
    rule = _BASELINES.get((framework, target, strategy))
    if rule is None:
        raise ValueError(f"No framework baseline for {framework}@{target}/{strategy}")
    return rule


def source_version(framework, facts):
    if framework == "deepspeed":
        rule = (facts or {}).get("derived", {}).get("placement:zero_bucket", {}).get("value", {})
        return rule.get("version")
    return None


def describe_baselines(frameworks=None, strategies=None):
    """Return independent copies suitable for inspection and resume checks."""
    summaries = {}
    for framework in STRATEGIES if frameworks is None else frameworks:
        for strategy in STRATEGIES[framework]:
            if strategies is None or strategy in strategies:
                version = frameworks.get(framework) if isinstance(frameworks, dict) else None
                rule = get_baseline(framework, strategy, version=version)
                summaries[rule.key] = rule.describe()
    return summaries
