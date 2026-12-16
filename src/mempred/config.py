"""Unified declarative TrainingPlan configuration and validation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from .schema import normalize_dtype


@dataclass(frozen=True)
class TrainingPlan:
    # Workload
    micro_batch_size: int = 1
    sequence_length: int = 2048
    microbatch_seq_lens: Optional[Tuple[int, ...]] = None
    grad_accum_steps: int = 1
    num_steps: int = 2

    # Parallelism
    world_size: int = 1
    fsdp_size: int = 1
    tp_size: int = 1
    pp_size: int = 1
    pp_stage: int = 0
    pp_schedule: str = "none"  # none | 1f1b
    cp_size: int = 1
    ep_size: int = 1
    rank: int = 0
    device_id: int = 0

    # Sharding strategy
    sharding_strategy: str = "fsdp2"  # none | ddp | zero1 | zero2 | zero3 | fsdp2 | hsdp

    # Precision & quantization
    weight_dtype: str = "bf16"
    compute_dtype: str = "bf16"
    reduce_dtype: str = "fp32"
    grad_dtype: str = "bf16"
    master_dtype: str = "none"  # none | fp32
    moment_dtype: str = "bf16"
    quant_bits: Optional[int] = None
    quant_group_size: int = 64
    quant_scale_dtype: str = "bf16"

    # Trainable scope & PEFT
    trainable_scope: str = "full"  # full | head_only | lora
    lora_rank: int = 8
    lora_targets: Tuple[str, ...] = ("linear",)

    # Optimizer & gradients
    optimizer: str = "adamw_fused"  # adamw_foreach | adamw_fused | adamw_single | sgd | adafactor
    amsgrad: bool = False
    sgd_momentum: float = 0.9
    zero_grad_set_to_none: bool = True
    resident_grad_budget_bytes: int = 0

    # Offload, prefetch, checkpointing, FSDP wrap
    cpu_offload_params: bool = False
    cpu_offload_optimizer: bool = False
    vp_host_by_cpu: bool = True
    fsdp_wrap_granularity: str = "coarse_layer"  # coarse_layer | fine_grained
    fwd_prefetch: int = 0
    bwd_prefetch: int = 0
    async_reduce_scatter_overlap: bool = True
    all_gather_dual_buffer: bool = True
    hsdp_defer_replica_sync: Optional[bool] = None
    activation_checkpointing: str = "full_layer"  # none | full_layer | selective_linear_only
    activation_offload: bool = False
    activation_offload_prefetch_window: int = 2

    # Kernels, workspace & allocator
    attention_impl: str = "flash"  # flash | eager
    loss_impl: str = "raw_ce"  # raw_ce | chunked_cce
    cce_tile_tokens: int = 128
    base_runtime_bytes: int = 0
    init_workspace_bytes: int = 0
    op_workspace_bytes: int = 0
    reserved_overhead_low: float = 1.15
    reserved_overhead_high: float = 1.45
    inference_only: bool = False
    inplace_relu: bool = True
    release_logits_before_backward: bool = False
    reshard_after_forward: bool = True

    def __post_init__(self) -> None:
        # Normalize dtype fields using object.__setattr__ (frozen dataclass)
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

        if self.master_dtype not in ("none", "fp32"):
            raise ValueError(f"master_dtype must be 'none' or 'fp32', got {self.master_dtype!r}")

        positive_ints = (
            "micro_batch_size",
            "sequence_length",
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
            "cce_tile_tokens",
            "activation_offload_prefetch_window",
        )
        for k in positive_ints:
            if getattr(self, k) <= 0:
                raise ValueError(f"{k} must be > 0, got {getattr(self, k)}")

        non_neg_ints = (
            "pp_stage",
            "rank",
            "device_id",
            "fwd_prefetch",
            "bwd_prefetch",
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
        if self.pp_stage >= self.pp_size:
            raise ValueError("pp_stage must be < pp_size")

        model_parallel = self.tp_size * self.pp_size * self.cp_size
        if self.world_size % model_parallel != 0:
            raise ValueError("world_size must be divisible by tp_size * pp_size * cp_size")
        dp_world = self.world_size // model_parallel
        if dp_world % self.fsdp_size != 0:
            raise ValueError("DP world (world_size // (tp*pp*cp)) must be divisible by fsdp_size")
        if self.world_size % self.ep_size != 0:
            raise ValueError("world_size must be divisible by ep_size")

        if self.sharding_strategy not in ("none", "ddp", "zero1", "zero2", "zero3", "fsdp2", "hsdp"):
            raise ValueError(f"Unsupported sharding_strategy: {self.sharding_strategy!r}")
        if self.pp_schedule not in ("none", "1f1b"):
            raise ValueError(f"Unsupported pp_schedule: {self.pp_schedule!r}")
        if self.trainable_scope not in ("full", "head_only", "lora"):
            raise ValueError(f"Unsupported trainable_scope: {self.trainable_scope!r}")
        if self.optimizer not in ("adamw_foreach", "adamw_fused", "adamw_single", "sgd", "adafactor"):
            raise ValueError(f"Unsupported optimizer: {self.optimizer!r}")
        if self.fsdp_wrap_granularity not in ("coarse_layer", "fine_grained"):
            raise ValueError(f"Unsupported fsdp_wrap_granularity: {self.fsdp_wrap_granularity!r}")
        if self.activation_checkpointing not in ("none", "full_layer", "selective_linear_only"):
            raise ValueError(f"Unsupported activation_checkpointing: {self.activation_checkpointing!r}")
        if self.activation_offload and self.activation_checkpointing == "none":
            raise ValueError("activation_offload requires activation checkpointing")
        if self.attention_impl not in ("flash", "eager"):
            raise ValueError(f"Unsupported attention_impl: {self.attention_impl!r}")
        if self.loss_impl not in ("raw_ce", "chunked_cce"):
            raise ValueError(f"Unsupported loss_impl: {self.loss_impl!r}")
        if self.quant_bits is not None and self.quant_bits not in (2, 3, 4, 8):
            raise ValueError(f"Unsupported quant_bits: {self.quant_bits!r}")

        if self.microbatch_seq_lens is not None:
            object.__setattr__(self, "microbatch_seq_lens", tuple(int(x) for x in self.microbatch_seq_lens))
        object.__setattr__(self, "lora_targets", tuple(str(x) for x in self.lora_targets))

    @property
    def dp_replicas(self) -> int:
        dp_world = self.world_size // (self.tp_size * self.pp_size * self.cp_size)
        return dp_world // self.fsdp_size

    @property
    def effective_hsdp_defer_sync(self) -> bool:
        if self.hsdp_defer_replica_sync is not None:
            return self.hsdp_defer_replica_sync
        return (
            self.sharding_strategy in ("fsdp2", "hsdp")
            and self.dp_replicas > 1
            and self.cpu_offload_params
        )

    @property
    def effective_cpu_offload_optimizer(self) -> bool:
        return self.cpu_offload_optimizer or self.cpu_offload_params

    @property
    def step_microbatches(self) -> Tuple[int, ...]:
        if self.microbatch_seq_lens is not None:
            return self.microbatch_seq_lens
        return (self.sequence_length,) * self.grad_accum_steps

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["dp_replicas"] = self.dp_replicas
        d["effective_hsdp_defer_sync"] = self.effective_hsdp_defer_sync
        return d

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "TrainingPlan":
        valid = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
        if "microbatch_seq_lens" in valid and valid["microbatch_seq_lens"] is not None:
            valid["microbatch_seq_lens"] = tuple(int(x) for x in valid["microbatch_seq_lens"])
        if "lora_targets" in valid and valid["lora_targets"] is not None:
            valid["lora_targets"] = tuple(str(x) for x in valid["lora_targets"])
        return cls(**valid)

    @classmethod
    def from_json(cls, path: Path) -> "TrainingPlan":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)
