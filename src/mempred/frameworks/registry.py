"""Version-pinned open-source training framework profiles & RuntimeSpec presets."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

from ..runtime_spec import RuntimeSpec


@dataclass(frozen=True)
class FrameworkProfile:
    profile_id: str
    framework: str
    version: str
    source_references: Tuple[str, ...]
    semantics_notes: str
    default_runtime_spec: RuntimeSpec = field(default_factory=RuntimeSpec)
    implicit_backward_window: int = 0
    eager_sharded_reduction: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "framework": self.framework,
            "version": self.version,
            "source_references": list(self.source_references),
            "semantics_notes": self.semantics_notes,
            "runtime_spec": self.default_runtime_spec.to_dict(),
            "implicit_backward_window": self.implicit_backward_window,
            "eager_sharded_reduction": self.eager_sharded_reduction,
        }


_PROFILES: Dict[str, FrameworkProfile] = {
    "pytorch_2.10_fsdp1": FrameworkProfile(
        profile_id="pytorch_2.10_fsdp1", framework="PyTorch", version="2.10",
        implicit_backward_window=1,
        source_references=("torch/distributed/fsdp/_flat_param.py", "torch/distributed/fsdp/_runtime_utils.py"),
        semantics_notes="One FlatParameter per unit. Root retains gathered storage. "
                        "reshard_after_forward selects FULL_SHARD or SHARD_GRAD_OP.",
        default_runtime_spec=RuntimeSpec(profile_id="pytorch_2.10_fsdp1", framework="PyTorch", version="2.10",
                                         persistent_grad_buffer=False, release_backward_ag_after_copy=False),
    ),
    "pytorch_2.10_fsdp2": FrameworkProfile(
        profile_id="pytorch_2.10_fsdp2",
        implicit_backward_window=1,
        eager_sharded_reduction=True,
        framework="PyTorch",
        version="2.10",
        source_references=(
            "torch/distributed/fsdp/_fully_shard/_fsdp_param_group.py",
            "torch/distributed/fsdp/_fully_shard/_fsdp_collectives.py",
            "torch/distributed/fsdp/_fully_shard/_fsdp_common.py",
            "torch/optim/adamw.py",
            "torch/utils/checkpoint.py",
        ),
        semantics_notes=(
            "Uniform per-fully_shard-unit unshard/reshard_after_forward/post_backward; "
            "frees backward AG communication storage at copy-out, not at post_backward; "
            "models foreach_reduce staging and asynchronous reduce_scatter overlap; "
            "releases AG comm buffer after forward even when reshard_after_forward=False; "
            "HSDP defers DP all-reduce of FP32 RS shards to root post-backward callback."
        ),
        default_runtime_spec=RuntimeSpec(
            profile_id="pytorch_2.10_fsdp2",
            framework="PyTorch",
            version="2.10",
            persistent_grad_buffer=False,
            keep_comm_buffer_on_noreshard=False,
            release_backward_ag_after_copy=True,
            defer_dp_allreduce_to_root=None,
        ),
    ),
    "pytorch_2.x_single": FrameworkProfile(
        profile_id="pytorch_2.x_single",
        framework="PyTorch",
        version="2.x",
        source_references=(
            "torch/autograd/graph.py",
            "torch/optim/adamw.py",
            "torch/optim/sgd.py",
            "torch/utils/checkpoint.py",
        ),
        semantics_notes=(
            "Single-device eager autograd execution without distributed collectives; "
            "lazy Step-1 optimizer state init and _multi_tensor_adam foreach_sqrt temps."
        ),
        default_runtime_spec=RuntimeSpec(
            profile_id="pytorch_2.x_single",
            framework="PyTorch",
            version="2.x",
            persistent_grad_buffer=None,
        ),
    ),
    "pytorch_2.x_ddp": FrameworkProfile(
        profile_id="pytorch_2.x_ddp",
        framework="PyTorch",
        version="2.x",
        source_references=(
            "torch/nn/parallel/distributed.py",
            "torch/csrc/distributed/c10d/reducer.cpp",
            "torch/optim/adamw.py",
        ),
        semantics_notes=(
            "Replicated parameters with persistent Reducer gradient buckets (preset assumes gradient_as_bucket_view=True); "
            "set gradient_as_bucket_view=False for separate param.grad copies."
        ),
        default_runtime_spec=RuntimeSpec(
            profile_id="pytorch_2.x_ddp",
            framework="PyTorch",
            version="2.x",
            persistent_grad_buffer=True,
            separate_param_grad_copy=False,
        ),
    ),
    "deepspeed_zero1": FrameworkProfile(
        profile_id="deepspeed_zero1",
        framework="DeepSpeed",
        version="ZeRO-1",
        source_references=("deepspeed/runtime/zero/stage_1_and_2.py",),
        semantics_notes=(
            "Shards optimizer states across DP ranks; parameters and gradients stay unsharded; "
            "flat FP32 sub-group grad conversion + single-tensor Adam step."
        ),
        default_runtime_spec=RuntimeSpec(
            profile_id="deepspeed_zero1",
            framework="DeepSpeed",
            version="ZeRO-1",
            persistent_grad_buffer=False,
            optimizer_temp_mode="flat_single_2x_plus_fp32_grad",
        ),
    ),
    "deepspeed_zero2": FrameworkProfile(
        profile_id="deepspeed_zero2",
        framework="DeepSpeed",
        version="ZeRO-2",
        source_references=("deepspeed/runtime/zero/stage_1_and_2.py",),
        semantics_notes=(
            "Shards optimizer states and reduced gradients across DP ranks; weights unsharded; "
            "flat FP32 sub-group grad conversion + single-tensor Adam step."
        ),
        default_runtime_spec=RuntimeSpec(
            profile_id="deepspeed_zero2",
            framework="DeepSpeed",
            version="ZeRO-2",
            persistent_grad_buffer=False,
            optimizer_temp_mode="flat_single_2x_plus_fp32_grad",
        ),
    ),
    "deepspeed_zero3": FrameworkProfile(
        profile_id="deepspeed_zero3",
        framework="DeepSpeed",
        version="ZeRO-3",
        source_references=(
            "deepspeed/runtime/zero/partition_parameters.py",
            "deepspeed/runtime/zero/stage3.py",
        ),
        semantics_notes=(
            "Shards weights, flat persistent partitioned gradients, and optimizer states across DP ranks "
            "with _prepare_fp32_grad_for_sub_group + single-tensor Adam temps."
        ),
        default_runtime_spec=RuntimeSpec(
            profile_id="deepspeed_zero3",
            framework="DeepSpeed",
            version="ZeRO-3",
            persistent_grad_buffer=True,
            optimizer_temp_mode="flat_single_2x_plus_fp32_grad",
        ),
    ),
}


def get_framework_profile(
    profile_id: str,
    runtime_spec: Optional[RuntimeSpec] = None,
) -> FrameworkProfile:
    if profile_id == "custom" or profile_id.startswith("custom:"):
        rs = runtime_spec or RuntimeSpec(profile_id=profile_id)
        return FrameworkProfile(
            profile_id=profile_id,
            framework=rs.framework,
            version=rs.version,
            source_references=rs.source_references,
            semantics_notes=rs.semantics_notes or "User-declared custom RuntimeSpec profile.",
            default_runtime_spec=rs,
        )
    if profile_id not in _PROFILES:
        raise ValueError(
            f"Unsupported framework_profile {profile_id!r}; available={sorted(_PROFILES)} or 'custom[:name]'"
        )
    base = _PROFILES[profile_id]
    if runtime_spec is None:
        return base
    merged = base.default_runtime_spec.merge_overlay(runtime_spec)
    return FrameworkProfile(
        profile_id=base.profile_id,
        framework=merged.framework,
        version=merged.version,
        source_references=merged.source_references or base.source_references,
        semantics_notes=merged.semantics_notes or base.semantics_notes,
        default_runtime_spec=merged,
        implicit_backward_window=base.implicit_backward_window,
        eager_sharded_reduction=base.eager_sharded_reduction,
    )
