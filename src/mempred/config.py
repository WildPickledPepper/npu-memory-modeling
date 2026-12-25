"""Unified declarative framework-side TrainingPlan configuration and validation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from .runtime_spec import RuntimeSpec
from .schema import normalize_dtype

SUPPORTED_FRAMEWORK_PROFILES: Tuple[str, ...] = (
    "pytorch_2.10_fsdp1",
    "pytorch_2.10_fsdp2",
    "pytorch_2.x_single",
    "pytorch_2.x_ddp",
    "deepspeed_zero1",
    "deepspeed_zero2",
    "deepspeed_zero3",
)


def is_valid_framework_profile(profile_id: str) -> bool:
    return (
        profile_id in SUPPORTED_FRAMEWORK_PROFILES
        or profile_id == "custom"
        or profile_id.startswith("custom:")
    )


class _ImplicitAccumulation(int):
    """Keep the omitted default distinguishable from an explicit 1 across dataclasses.replace."""


@dataclass(frozen=True)
class TrainingPlan:
    # Version-pinned preset or declarative "custom[:name]" + RuntimeSpec
    framework_profile: str = "custom"
    runtime_spec: Optional[RuntimeSpec] = None

    # Iteration & accumulation
    grad_accum_steps: int = _ImplicitAccumulation(1)
    grad_sync_mode: str = "every_microbatch"  # every_microbatch | last_microbatch
    num_steps: int = 2

    # Parallel topology
    world_size: int = 1
    fsdp_size: int = 1
    fsdp_root_unit: Optional[str] = None
    fsdp_flat_alignment: Optional[int] = None  # elements between original parameter starts
    zero_ipg_elements: Optional[int] = None  # temporary ZeRO-1/2 reduction bucket
    fsdp_mesh_ndim: Optional[int] = None  # A 1 x N mesh still creates a replica process group.
    tp_size: int = 1
    pp_size: int = 1
    pp_stage: int = 0
    pp_schedule: str = "none"  # none | 1f1b | fill_drain
    pp_stage_groups: Optional[Dict[int, Tuple[str, ...]]] = None
    cp_size: int = 1
    ep_size: int = 1
    rank: int = 0
    device_id: int = 0

    # Sharding & wrapping
    sharding_strategy: str = "fsdp2"  # none | ddp | zero1 | zero2 | zero3 | fsdp1 | fsdp2 | hsdp | custom
    wrap_units: Optional[Tuple[str, ...]] = None

    # Precision & quantization
    weight_dtype: str = "bf16"
    compute_dtype: str = "bf16"
    reduce_dtype: str = "fp32"
    grad_dtype: str = "bf16"
    main_grad_dtype: Optional[str] = None
    unit_reduce_dtypes: Optional[Dict[str, str]] = None
    gradient_as_bucket_view: Optional[bool] = None
    grad_bucket_elements: Optional[int] = None
    grad_bucket_alignment: Optional[int] = None
    overlap_grad_reduce: Optional[bool] = None
    master_dtype: str = "none"  # none | fp32
    moment_dtype: str = "bf16"
    quant_bits: Optional[int] = None
    quant_group_size: int = 64
    quant_scale_dtype: str = "bf16"

    # Trainable scope & PEFT
    trainable_scope: str = "full"  # full | head_only | lora
    lora_rank: int = 8
    lora_target_patterns: Tuple[str, ...] = ()
    head_roles: Tuple[str, ...] = ("head", "fc")

    # Optimizer & gradients
    optimizer: str = "adamw_fused"  # adamw_foreach | adamw_fused | adamw_single | sgd | adafactor
    amsgrad: bool = False
    sgd_momentum: float = 0.9
    zero_grad_set_to_none: bool = True
    resident_grad_budget_bytes: int = 0

    # Offload, prefetch, overlap & checkpointing
    cpu_offload_params: bool = False
    cpu_offload_optimizer: bool = False
    reshard_after_forward: bool = True
    all_gather_dual_buffer: bool = True
    fwd_prefetch: int = 0
    bwd_prefetch: Optional[int] = None  # None: use the framework's implicit prefetch
    disable_implicit_prefetch_units: Tuple[str, ...] = ()
    async_reduce_scatter_overlap: bool = True
    hsdp_defer_replica_sync: Optional[bool] = None
    activation_offload: bool = False
    activation_offload_prefetch_window: int = 2

    # Explicit vendor runtime/operator workspaces (default 0; never empirically estimated)
    base_runtime_bytes: int = 0
    init_workspace_bytes: int = 0
    op_workspace_bytes: int = 0
    backend: Optional[Dict[str, Any]] = None
    inference_only: bool = False
    cp_comm_type: Optional[str] = None
    fsdp_root_reshard_after_forward: Optional[bool] = None
    sequence_parallel: bool = False
    rank_devices: Optional[Tuple[int, ...]] = None
    rank_order: Optional[Tuple[int, ...]] = None
    tp_splits: Optional[Dict[str, Tuple[int, ...]]] = None
    cp_lengths: Optional[Tuple[int, ...]] = None
    ep_expert_counts: Optional[Tuple[int, ...]] = None
    ep_dispatch_splits: Optional[Dict[str, Tuple[Tuple[int, ...], ...]]] = None
    ep_routing: Optional[str] = None

    def __post_init__(self) -> None:
        for value in (self.grad_bucket_elements, self.grad_bucket_alignment):
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError("Gradient bucket sizes must be positive integer element counts")
        if self.overlap_grad_reduce is not None and type(self.overlap_grad_reduce) is not bool:
            raise ValueError("overlap_grad_reduce must be boolean")
        if self.grad_bucket_elements is None and (self.grad_bucket_alignment or self.overlap_grad_reduce is not None):
            raise ValueError("Specify grad_bucket_elements for gradient bucket options")
        if self.cp_comm_type is not None and (
                not isinstance(self.cp_comm_type, str) or not self.cp_comm_type.strip()):
            raise ValueError("cp_comm_type must be one nonempty communication policy shared by all layers")
        if self.backend is not None:
            from .backend import validate_backend
            validate_backend(self.backend)
        if not is_valid_framework_profile(self.framework_profile):
            raise ValueError(
                f"Unsupported framework_profile {self.framework_profile!r}; "
                f"expected one of {SUPPORTED_FRAMEWORK_PROFILES} or 'custom[:name]'"
            )
        if self.runtime_spec is not None and isinstance(self.runtime_spec, dict):
            object.__setattr__(self, "runtime_spec", RuntimeSpec.from_dict(self.runtime_spec))

        for field_name in (
            "weight_dtype",
            "compute_dtype",
            "reduce_dtype",
            "grad_dtype",
            "master_dtype",
            "moment_dtype",
            "quant_scale_dtype",
        ):
            object.__setattr__(self, field_name, normalize_dtype(getattr(self, field_name)))

        if self.main_grad_dtype is not None:
            object.__setattr__(self, "main_grad_dtype", normalize_dtype(self.main_grad_dtype))
            if self.main_grad_dtype not in ("fp32", "bf16", "fp16"):
                raise ValueError("Invalid main_grad_dtype")
        if self.unit_reduce_dtypes is not None:
            if not isinstance(self.unit_reduce_dtypes, dict):
                raise ValueError("Expected unit_reduce_dtypes mapping")
            mapping = {name: normalize_dtype(dt) for name, dt in self.unit_reduce_dtypes.items()}
            if any(not isinstance(k, str) or not k or v not in ("fp32", "bf16", "fp16")
                   for k, v in mapping.items()):
                raise ValueError("Invalid unit_reduce_dtypes")
            object.__setattr__(self, "unit_reduce_dtypes", mapping)
        if self.gradient_as_bucket_view is not None and (
                type(self.gradient_as_bucket_view) is not bool or self.framework_profile != "pytorch_2.x_ddp"):
            raise ValueError("gradient_as_bucket_view requires a boolean and a PyTorch DDP profile")

        if self.master_dtype not in ("none", "fp32"):
            raise ValueError(f"master_dtype must be 'none' or 'fp32', got {self.master_dtype!r}")

        positive_ints = (
            "grad_accum_steps",
            "num_steps",
            "world_size",
            "fsdp_size",
            "tp_size",
            "pp_size",
            "cp_size",
            "ep_size",
            "lora_rank",
            "quant_group_size",
            "activation_offload_prefetch_window",
        )
        for k in positive_ints:
            if getattr(self, k) <= 0:
                raise ValueError(f"{k} must be > 0, got {getattr(self, k)}")

        for key in ("fwd_prefetch", "bwd_prefetch"):
            depth = getattr(self, key)
            if key == "bwd_prefetch" and depth is None:
                continue
            if type(depth) is not int or depth < 0:
                raise ValueError(f"{key} must be a non-negative integer, got {depth!r}")
        units = self.disable_implicit_prefetch_units
        if (not isinstance(units, (list, tuple)) or any(not isinstance(u, str) or not u for u in units)
                or len(set(units)) != len(units)):
            raise ValueError("Expected unique wrap unit names for disable_implicit_prefetch_units")
        if units and (self.framework_profile != "pytorch_2.10_fsdp2" or self.bwd_prefetch is not None):
            raise ValueError("Scoped implicit prefetch requires FSDP2 with bwd_prefetch=null")
        object.__setattr__(self, "disable_implicit_prefetch_units", tuple(units))

        non_neg_ints = (
            "pp_stage",
            "rank",
            "device_id",
            "resident_grad_budget_bytes",
            "base_runtime_bytes",
            "init_workspace_bytes",
            "op_workspace_bytes",
        )
        for k in non_neg_ints:
            if getattr(self, k) < 0:
                raise ValueError(f"{k} must be >= 0, got {getattr(self, k)}")

        if self.rank >= self.world_size:
            raise ValueError("rank must be < world_size")
        for field in ("rank_order", "rank_devices"):
            mapping = getattr(self, field)
            if mapping is None:
                continue
            if (not isinstance(mapping, (list, tuple)) or len(mapping) != self.world_size
                    or any(type(i) is not int or i < 0 for i in mapping)
                    or (field == "rank_order" and set(mapping) != set(range(self.world_size)))):
                raise ValueError(f"Invalid {field} for world_size={self.world_size}")
            object.__setattr__(self, field, tuple(mapping))
        if self.rank_devices is not None:
            object.__setattr__(self, "device_id", self.rank_devices[self.rank])
        if self.rank_order is not None:
            object.__setattr__(self, "pp_stage", self.rank_slot(self.rank) // (self.tp_size*self.cp_size) % self.pp_size)

        def widths(name, values, size):
            if (size < 2 or not isinstance(values, (list, tuple)) or len(values) != size
                    or any(type(v) is not int or v <= 0 for v in values)):
                raise ValueError(f"{name} requires one positive width per participating rank")
            return tuple(values)

        if self.tp_splits is not None:
            if not isinstance(self.tp_splits, dict) or not self.tp_splits or any(
                    not isinstance(k, str) or not k for k in self.tp_splits):
                raise ValueError("tp_splits must be keyed by parameter owner")
            object.__setattr__(self, "tp_splits", {k: widths(k, v, self.tp_size) for k, v in self.tp_splits.items()})
        if self.cp_lengths is not None:
            object.__setattr__(self, "cp_lengths", widths("cp_lengths", self.cp_lengths, self.cp_size))
        if self.ep_expert_counts is not None:
            object.__setattr__(self, "ep_expert_counts", widths("ep_expert_counts", self.ep_expert_counts, self.ep_size))
        if self.ep_routing not in (None, "balanced", "upper_bound"):
            raise ValueError("ep_routing must be balanced or upper_bound")
        if self.ep_routing is not None and self.ep_dispatch_splits is not None:
            raise ValueError("Choose ep_routing or ep_dispatch_splits, not both")
        if self.ep_dispatch_splits is not None:
            splits = self.ep_dispatch_splits
            if not isinstance(splits, dict) or not splits or self.ep_size < 2:
                raise ValueError("ep_dispatch_splits requires a dispatch mapping and ep_size > 1")
            normalized = {}
            for key, matrix in splits.items():
                if (not isinstance(key, str) or not key or not isinstance(matrix, (tuple, list))
                        or len(matrix) != self.ep_size or any(
                            not isinstance(row, (tuple, list)) or len(row) != self.ep_size
                            or any(type(v) is not int or v < 0 for v in row) for row in matrix)):
                    raise ValueError("Expected one nonnegative EP source-by-destination matrix per dispatch")
                normalized[key] = tuple(tuple(row) for row in matrix)
            object.__setattr__(self, "ep_dispatch_splits", normalized)
        if self.pp_stage >= self.pp_size:
            raise ValueError("pp_stage must be < pp_size")

        model_parallel = self.tp_size * self.pp_size * self.cp_size
        if self.world_size % model_parallel != 0:
            raise ValueError("world_size must be divisible by tp_size * pp_size * cp_size")
        dp_world = self.world_size // model_parallel
        if dp_world % self.fsdp_size != 0:
            raise ValueError("DP world (world_size // (tp*pp*cp)) must be divisible by fsdp_size")
        if self.fsdp_mesh_ndim is not None:
            if type(self.fsdp_mesh_ndim) is not int or self.fsdp_mesh_ndim not in (1, 2):
                raise ValueError("fsdp_mesh_ndim must be 1 or 2")
            if self.fsdp_mesh_ndim == 1 and self.dp_replicas > 1:
                raise ValueError("A replicated FSDP mesh needs two dimensions")
        if self.world_size % self.ep_size != 0:
            raise ValueError("world_size must be divisible by ep_size")

        if self.fsdp_root_unit is not None and (
                not isinstance(self.fsdp_root_unit, str) or not self.fsdp_root_unit.strip()
                or self.framework_profile not in ("pytorch_2.10_fsdp1", "pytorch_2.10_fsdp2")):
            raise ValueError("fsdp_root_unit requires an FSDP root group name")
        if self.fsdp_root_reshard_after_forward is not None and (
                type(self.fsdp_root_reshard_after_forward) is not bool or not self.fsdp_root_unit
                or self.framework_profile != "pytorch_2.10_fsdp2"):
            raise ValueError("Root reshard policy requires an FSDP2 root group")
        if self.fsdp_root_unit and self.framework_profile == "pytorch_2.10_fsdp2" and self.pp_size != 1:
            raise ValueError("FSDP2 root ownership requires a single pipeline stage")
        if type(self.sequence_parallel) is not bool or (self.sequence_parallel and self.tp_size <= 1):
            raise ValueError("sequence_parallel requires tensor parallelism (tp_size > 1)")
        if self.fsdp_flat_alignment is not None and (
                type(self.fsdp_flat_alignment) is not int or self.fsdp_flat_alignment < 1
                or self.framework_profile != "pytorch_2.10_fsdp1"):
            raise ValueError("fsdp_flat_alignment requires an FSDP1 profile and positive element count")
        if self.zero_ipg_elements is not None and (
                type(self.zero_ipg_elements) is not int or self.zero_ipg_elements < 1
                or self.framework_profile not in ("deepspeed_zero1", "deepspeed_zero2")
                or self.framework_profile != f"deepspeed_{self.sharding_strategy}"):
            raise ValueError("zero_ipg_elements requires a matching ZeRO-1/2 profile and positive element count")
        if self.framework_profile == "pytorch_2.10_fsdp1":
            if self.sharding_strategy not in ("fsdp1", "fsdp2", "zero3") or self.dp_replicas != 1:
                raise ValueError("FSDP1 preset requires fully sharded placement without replicas")
            if self.grad_sync_mode != "every_microbatch":
                raise ValueError("FSDP1 preset does not support no_sync")
        elif self.sharding_strategy == "fsdp1" and not self.framework_profile.startswith("custom"):
            raise ValueError("fsdp1 requires a matching profile")
        if self.sharding_strategy not in ("fsdp1", "none", "ddp", "zero1", "zero2", "zero3", "fsdp2", "hsdp", "custom"):
            raise ValueError(f"Unsupported sharding_strategy: {self.sharding_strategy!r}")
        if self.grad_sync_mode not in ("every_microbatch", "last_microbatch"):
            raise ValueError(
                f"Unsupported grad_sync_mode {self.grad_sync_mode!r}; expected 'every_microbatch' or 'last_microbatch'"
            )
        if self.pp_schedule not in ("none", "1f1b", "fill_drain"):
            raise ValueError(f"Unsupported pp_schedule: {self.pp_schedule!r}")
        if self.trainable_scope not in ("full", "head_only", "lora"):
            raise ValueError(f"Unsupported trainable_scope: {self.trainable_scope!r}")
        if self.optimizer not in ("adamw_foreach", "adamw_fused", "adamw_single", "sgd", "adafactor"):
            raise ValueError(f"Unsupported optimizer: {self.optimizer!r}")
        if self.quant_bits is not None and self.quant_bits not in (2, 3, 4, 8):
            raise ValueError(f"Unsupported quant_bits: {self.quant_bits!r}")

        if self.wrap_units is not None:
            object.__setattr__(self, "wrap_units", tuple(str(x) for x in self.wrap_units))
        if self.pp_stage_groups is not None:
            normalized_pp = {int(k): tuple(str(g) for g in v) for k, v in self.pp_stage_groups.items()}
            object.__setattr__(self, "pp_stage_groups", normalized_pp)
        object.__setattr__(self, "lora_target_patterns", tuple(str(x) for x in self.lora_target_patterns))
        object.__setattr__(self, "head_roles", tuple(str(x) for x in self.head_roles))

    def reduction_dtype(self, unit: str) -> str:
        return (self.unit_reduce_dtypes or {}).get(unit, self.reduce_dtype)

    def rank_slot(self, rank: int) -> int:
        """Mesh order from outer to inner is DP, PP, CP, TP."""
        return rank if self.rank_order is None else self.rank_order.index(rank)

    @property
    def dp_rank(self) -> int:
        return self.rank_slot(self.rank) // (self.tp_size * self.cp_size * self.pp_size)

    @property
    def tp_rank(self) -> int:
        return self.rank_slot(self.rank) % self.tp_size

    @property
    def cp_rank(self) -> int:
        return self.rank_slot(self.rank) // self.tp_size % self.cp_size

    @property
    def stage_rank(self) -> int:
        stride = self.tp_size * self.cp_size
        return self.dp_rank * stride + self.rank_slot(self.rank) % stride

    @property
    def ep_rank(self) -> Optional[int]:
        if self.runtime_spec and self.runtime_spec.framework == "fsdpturbo":
            return self.stage_rank % self.ep_size
        if (self.dp_replicas * self.fsdp_size) % self.ep_size:
            return None
        return self.dp_rank % self.ep_size

    @property
    def accumulation_is_default(self) -> bool:
        return isinstance(self.grad_accum_steps, _ImplicitAccumulation)

    def resolved_runtime_spec(self) -> RuntimeSpec:
        from .frameworks.registry import get_framework_profile

        rs = get_framework_profile(self.framework_profile, self.runtime_spec).default_runtime_spec
        if self.gradient_as_bucket_view is not None:
            from dataclasses import replace
            rs = replace(rs, separate_param_grad_copy=not self.gradient_as_bucket_view)
        return rs

    @property
    def dp_replicas(self) -> int:
        dp_world = self.world_size // (self.tp_size * self.pp_size * self.cp_size)
        return dp_world // self.fsdp_size

    @property
    def has_replica_group(self) -> bool:
        if self.fsdp_mesh_ndim is not None:
            return self.fsdp_mesh_ndim == 2
        return self.dp_replicas > 1 or self.sharding_strategy == "hsdp"

    @property
    def effective_bwd_prefetch(self) -> int:
        if self.bwd_prefetch is not None:
            return self.bwd_prefetch
        from .frameworks.registry import get_framework_profile
        profile = get_framework_profile(self.framework_profile, self.runtime_spec)
        return profile.implicit_backward_window if self.fsdp_size > 1 else 0

    @property
    def effective_hsdp_defer_sync(self) -> bool:
        if self.hsdp_defer_replica_sync is not None:
            return self.hsdp_defer_replica_sync
        rs = self.resolved_runtime_spec()
        if rs.defer_dp_allreduce_to_root is not None:
            return rs.defer_dp_allreduce_to_root
        if self.framework_profile == "pytorch_2.10_fsdp2" and self.fsdp_mesh_ndim is not None:
            # Having a replica group retains a reference, not necessarily a deferred collective.
            return False
        return (not self.framework_profile.startswith("custom")
                and self.sharding_strategy in ("fsdp2", "hsdp") and self.dp_replicas > 1)

    @property
    def effective_cpu_offload_optimizer(self) -> bool:
        return self.cpu_offload_optimizer or self.cpu_offload_params

    @property
    def effective_persistent_grad_buffer(self) -> bool:
        if (self.framework_profile, self.sharding_strategy) in (
                ("deepspeed_zero1", "zero1"), ("deepspeed_zero2", "zero2")):
            # stage_1_and_2.step clears averaged gradients after preparing the FP32 partition.
            return bool(self.resolved_runtime_spec().persistent_grad_buffer) and not self.cpu_offload_params
        return self.resolved_runtime_spec().effective_persistent_grad_buffer(
            self.cpu_offload_params,
            self.zero_grad_set_to_none,
        )

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if self.accumulation_is_default:
            d["grad_accum_steps"] = int(self.grad_accum_steps)
        for key in ("main_grad_dtype", "unit_reduce_dtypes", "gradient_as_bucket_view", "fsdp_root_unit",
                    "fsdp_flat_alignment", "fsdp_root_reshard_after_forward", "zero_ipg_elements",
                    "grad_bucket_elements", "grad_bucket_alignment", "overlap_grad_reduce",
                    "rank_devices", "rank_order", "ep_dispatch_splits", "ep_expert_counts", "tp_splits",
                    "cp_lengths", "ep_routing"):
            if d[key] is None:
                d.pop(key)
        if not self.disable_implicit_prefetch_units:
            d.pop("disable_implicit_prefetch_units")
        if not self.sequence_parallel:
            d.pop("sequence_parallel")
        if self.fsdp_mesh_ndim is None:
            d.pop("fsdp_mesh_ndim")  # Keep existing reviewed program digests valid.
        if self.cp_comm_type is None:
            d.pop("cp_comm_type")
        if self.backend is None:
            d.pop("backend")  # Existing source bindings have no hardware key.
        if self.runtime_spec is not None:
            d["runtime_spec"] = self.runtime_spec.to_dict()
        if self.pp_stage_groups is not None:
            d["pp_stage_groups"] = {str(k): list(v) for k, v in self.pp_stage_groups.items()}
        d["dp_replicas"] = self.dp_replicas
        d["effective_bwd_prefetch"] = self.effective_bwd_prefetch
        d["effective_hsdp_defer_sync"] = self.effective_hsdp_defer_sync
        d["effective_persistent_grad_buffer"] = self.effective_persistent_grad_buffer
        return d

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "TrainingPlan":
        unknown = [k for k in raw if k not in cls.__dataclass_fields__ and not str(k).startswith("_")]
        if unknown:
            raise ValueError(f"Unknown TrainingPlan fields: {unknown}")
        valid = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
        if valid.get("runtime_spec") is not None and isinstance(valid["runtime_spec"], dict):
            valid["runtime_spec"] = RuntimeSpec.from_dict(valid["runtime_spec"])
        if valid.get("wrap_units") is not None:
            valid["wrap_units"] = tuple(str(x) for x in valid["wrap_units"])
        if valid.get("pp_stage_groups") is not None:
            valid["pp_stage_groups"] = {int(k): tuple(str(g) for g in v) for k, v in valid["pp_stage_groups"].items()}
        if valid.get("lora_target_patterns") is not None:
            valid["lora_target_patterns"] = tuple(str(x) for x in valid["lora_target_patterns"])
        if valid.get("head_roles") is not None:
            valid["head_roles"] = tuple(str(x) for x in valid["head_roles"])
        return cls(**valid)

    @classmethod
    def from_json(cls, path: Path) -> "TrainingPlan":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)
