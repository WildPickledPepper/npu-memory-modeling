"""Canonical prediction schemas, dtype tables, and storage-ledger contracts."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

MIB = 1024 ** 2
GIB = 1024 ** 3

DTYPE_BYTES: Dict[str, int] = {
    "bf16": 2,
    "bfloat16": 2,
    "fp16": 2,
    "float16": 2,
    "fp32": 4,
    "float32": 4,
    "fp64": 8,
    "float64": 8,
    "int8": 1,
    "uint8": 1,
    "int32": 4,
    "int64": 8,
    "bool": 1,
}

_DTYPE_ALIASES: Dict[str, str] = {
    "bf16": "bf16",
    "bfloat16": "bf16",
    "torch.bfloat16": "bf16",
    "fp16": "fp16",
    "float16": "fp16",
    "torch.float16": "fp16",
    "fp32": "fp32",
    "float32": "fp32",
    "torch.float32": "fp32",
    "fp64": "fp64",
    "float64": "fp64",
    "int8": "int8",
    "uint8": "uint8",
    "int32": "int32",
    "int64": "int64",
    "bool": "bool",
    "none": "none",
}

STORAGE_CATEGORIES: Tuple[str, ...] = (
    "weight",
    "master",
    "moment",
    "gradient",
    "model_buffer",
    "other_buffer",
    "metadata_padding",
    "input",
    "activation",
    "checkpoint",
    "logits",
    "loss_buf",
    "gathered_weight",
    "comm_buffer",
    "full_grad",
    "grad_shard",
    "staging",
    "optimizer_temp",
    "workspace",
)


def normalize_dtype(dtype: str) -> str:
    key = str(dtype).strip().lower()
    if key not in _DTYPE_ALIASES:
        raise ValueError(f"Unsupported dtype: {dtype!r}")
    return _DTYPE_ALIASES[key]


def dtype_width(dtype: str) -> int:
    norm = normalize_dtype(dtype)
    if norm == "none":
        return 0
    return DTYPE_BYTES[norm]


@dataclass(frozen=True)
class ParameterSpec:
    name: str
    module_group: str
    shape: Tuple[int, ...]
    dtype: str = "bf16"
    role: str = "weight"  # embed, attn, mlp, expert, norm, head, vision, aux, conv, fc
    tied_to: Optional[str] = None
    tp_axis: Optional[str] = None  # "col" | "row" | None
    is_expert: bool = False
    trainable: bool = True
    host_only: bool = False
    quant_bits: Optional[int] = None
    quant_group_size: Optional[int] = None

    @property
    def numel(self) -> int:
        out = 1
        for d in self.shape:
            out *= d
        return out


@dataclass(frozen=True)
class BufferSpec:
    name: str
    module_group: str
    shape: Tuple[int, ...]
    dtype: str = "fp32"
    persistent: bool = True
    host_only: bool = False

    @property
    def numel(self) -> int:
        out = 1
        for d in self.shape:
            out *= d
        return out


@dataclass(frozen=True)
class LayerSpec:
    index: int
    kind: str  # transformer | hybrid_linear | hybrid_full | resnet_block
    attention_type: str  # full | linear | mla | none
    has_moe: bool
    num_experts: int
    top_k: int
    hc_count: int
    norm_fp32_upcast: bool
    attn_output_gate: bool
    q_dim: int
    kv_dim: int
    v_dim: int
    ffn_dim: int
    moe_ffn_dim: int
    shared_expert_ffn_dim: int
    linear_k_dim: int = 0
    linear_v_dim: int = 0
    linear_conv_k: int = 4
    norm_count: int = 2
    qsa_index_dim: int = 0
    mlp_type: str = "swiglu"  # swiglu | gelu_2proj
    q_lora_rank: int = 0
    kv_lora_rank: int = 0
    num_attention_heads: int = 0
    num_key_value_heads: int = 0


@dataclass(frozen=True)
class ModelSpec:
    name: str
    model_type: str
    architecture_family: str  # transformer | hybrid_moe | resnet
    hidden_size: int
    vocab_size: int
    num_layers: int
    tie_word_embeddings: bool
    layers: Tuple[LayerSpec, ...]
    parameters: Tuple[ParameterSpec, ...]
    buffers: Tuple[BufferSpec, ...]
    has_vision: bool = False
    vision_layers: int = 0
    vision_hidden: int = 0
    hc_count: int = 1
    source_overrides: Tuple[str, ...] = ()
    source_features: Tuple[str, ...] = ()
    notes: Tuple[str, ...] = ()
    # Optional ResNet-specific structural details
    num_classes: int = 10
    input_shape: Tuple[int, ...] = (1, 3, 244, 244)

    def module_groups(self) -> List[str]:
        seen: Dict[str, None] = {}
        for p in self.parameters:
            if not p.host_only and p.module_group not in seen:
                seen[p.module_group] = None
        return list(seen.keys())

    def summary(self) -> Dict[str, Any]:
        total_params = sum(p.numel for p in self.parameters if p.tied_to is None and not p.host_only)
        host_params = sum(p.numel for p in self.parameters if p.tied_to is None and p.host_only)
        total_buffers = sum(b.numel for b in self.buffers if not b.host_only)
        return {
            "name": self.name,
            "model_type": self.model_type,
            "architecture_family": self.architecture_family,
            "hidden_size": self.hidden_size,
            "vocab_size": self.vocab_size,
            "num_layers": self.num_layers,
            "hc_count": self.hc_count,
            "tie_word_embeddings": self.tie_word_embeddings,
            "device_parameter_elements": total_params,
            "host_only_parameter_elements": host_params,
            "device_buffer_elements": total_buffers,
            "source_overrides": list(self.source_overrides),
            "source_features": list(self.source_features),
        }


@dataclass(frozen=True)
class StaticStorageEntry:
    storage_id: str
    name: str
    aliases: Tuple[str, ...]
    category_y: str  # Y1_weight .. Y7_padding_meta, or cpu_offload
    shape: Tuple[int, ...]
    dtype: str
    nbytes: int
    device: str  # "device" | "cpu"
    shard_rule: str
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StaticLedger:
    rank: int
    device_id: int
    y1_weight: int
    y2_master: int
    y3_optimizer: int
    y4_grad_buffer: int
    y5_model_buffer: int
    y6_other_buffer: int
    y7_padding_meta: int
    resident_steady_bytes: int
    resident_init_bytes: int
    model_state_capacity_bytes: Dict[str, int]
    cpu_resident_bytes: int
    group_bytes: Dict[str, Dict[str, int]]
    entries: Tuple[StaticStorageEntry, ...]
    unknown_items: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rank": self.rank,
            "device_id": self.device_id,
            "y1_weight_bytes": self.y1_weight,
            "y2_master_bytes": self.y2_master,
            "y3_optimizer_bytes": self.y3_optimizer,
            "y4_grad_buffer_bytes": self.y4_grad_buffer,
            "y5_model_buffer_bytes": self.y5_model_buffer,
            "y6_other_buffer_bytes": self.y6_other_buffer,
            "y7_padding_meta_bytes": self.y7_padding_meta,
            "resident_init_bytes": self.resident_init_bytes,
            "resident_steady_bytes": self.resident_steady_bytes,
            "resident_steady_gib": round(self.resident_steady_bytes / GIB, 4),
            "model_state_capacity_bytes": dict(self.model_state_capacity_bytes),
            "cpu_resident_bytes": self.cpu_resident_bytes,
            "cpu_resident_gib": round(self.cpu_resident_bytes / GIB, 4),
            "group_bytes": {k: dict(v) for k, v in self.group_bytes.items()},
            "entry_count": len(self.entries),
            "entries": [e.to_dict() for e in self.entries[:60]],
            "unknown_items": list(self.unknown_items),
        }


@dataclass(frozen=True)
class PredictionResult:
    schema_version: str
    metric_scope: str
    rank: int
    device_id: int
    model_summary: Dict[str, Any]
    plan_summary: Dict[str, Any]
    static_ledger: StaticLedger
    cold_peak: Dict[str, Any]
    steady_peak: Dict[str, Any]
    phase_peaks: Dict[str, Any]
    event_table: List[Dict[str, Any]]
    timeline_curve: List[Dict[str, Any]]
    reserved_estimate_band: Dict[str, Any]
    unknown_items: Tuple[str, ...] = ()

    def to_dict(self, include_events: bool = False) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "schema_version": self.schema_version,
            "metric_scope": self.metric_scope,
            "rank": self.rank,
            "device_id": self.device_id,
            "model_summary": self.model_summary,
            "plan_summary": self.plan_summary,
            "static_ledger": self.static_ledger.to_dict(),
            "cold_peak": self.cold_peak,
            "steady_peak": self.steady_peak,
            "phase_peaks": self.phase_peaks,
            "reserved_estimate_band": self.reserved_estimate_band,
            "unknown_items": list(self.unknown_items),
            "event_count": len(self.event_table),
        }
        if include_events:
            data["event_table"] = self.event_table
            data["timeline_curve"] = self.timeline_curve
        return data
