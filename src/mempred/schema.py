"""Canonical prediction schemas, dtype tables, model-agnostic manifest, and ledger contracts."""

from __future__ import annotations

import ast
import json
import re
from dataclasses import asdict, dataclass, field
from functools import cached_property
from pathlib import Path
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
    "torch.float64": "fp64",
    "int8": "int8",
    "torch.int8": "int8",
    "uint8": "uint8",
    "torch.uint8": "uint8",
    "int32": "int32",
    "torch.int32": "int32",
    "int64": "int64",
    "torch.int64": "int64",
    "bool": "bool",
    "torch.bool": "bool",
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


def _eval_dim_ast(node: ast.AST, env: Dict[str, int]) -> int:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return int(node.value)
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise ValueError(f"Unknown symbolic dimension {node.id!r}; known dims={sorted(env)}")
        return int(env[node.id])
    if isinstance(node, ast.UnaryOp):
        v = _eval_dim_ast(node.operand, env)
        if isinstance(node.op, ast.UAdd):
            return v
        if isinstance(node.op, ast.USub):
            return -v
        raise ValueError(f"Unsupported unary operator in dimension expression")
    if isinstance(node, ast.BinOp):
        l = _eval_dim_ast(node.left, env)
        r = _eval_dim_ast(node.right, env)
        if isinstance(node.op, ast.Add):
            return l + r
        if isinstance(node.op, ast.Sub):
            return l - r
        if isinstance(node.op, ast.Mult):
            return l * r
        if isinstance(node.op, ast.FloorDiv):
            if r == 0:
                raise ValueError("Division by zero in dimension expression")
            return l // r
        raise ValueError(f"Unsupported binary operator in dimension expression")
    raise ValueError(f"Unsupported AST node in dimension expression: {ast.dump(node)}")


def eval_dim_expr(expr: Any, dims: Optional[Dict[str, int]] = None) -> int:
    """Safely evaluate an integer or arithmetic dimension expression against symbolic dims."""
    if isinstance(expr, int) and not isinstance(expr, bool):
        return int(expr)
    if isinstance(expr, str):
        tree = ast.parse(expr.strip(), mode="eval")
        return _eval_dim_ast(tree.body, dims or {})
    raise ValueError(f"Invalid shape dimension: {expr!r}")


def resolve_shape(shape: Any, dims: Optional[Dict[str, int]] = None) -> Tuple[int, ...]:
    """Resolve a shape list/tuple containing integers or symbolic arithmetic expressions."""
    resolved = tuple(eval_dim_expr(d, dims) for d in shape)
    for d in resolved:
        if d < 0:
            raise ValueError(f"Negative dimension in resolved shape {resolved}")
    return resolved


_IDX_EXPR_RE = re.compile(r"\{([a-zA-Z_]\w*(?:\s*[+-]\s*\d+)?)\}")


def format_index_template(value: Any, var_name: str, idx: int) -> Any:
    """Recursively substitute `{var}`, `{var-1}`, `{var+1}` inside strings, lists, and dicts."""
    if isinstance(value, str):
        def _repl(match: re.Match[str]) -> str:
            expr = match.group(1).replace(" ", "")
            if expr == var_name:
                return str(idx)
            if expr.startswith(var_name + "+"):
                return str(idx + int(expr[len(var_name) + 1 :]))
            if expr.startswith(var_name + "-"):
                return str(idx - int(expr[len(var_name) + 1 :]))
            return match.group(0)

        return _IDX_EXPR_RE.sub(_repl, value)
    if isinstance(value, list):
        return [format_index_template(v, var_name, idx) for v in value]
    if isinstance(value, tuple):
        return tuple(format_index_template(v, var_name, idx) for v in value)
    if isinstance(value, dict):
        return {k: format_index_template(v, var_name, idx) for k, v in value.items()}
    return value


def expand_repeated_specs(raw_items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Expand any item dict containing a `repeat` key (`int` or `{count, index_var, start}`)."""
    expanded: List[Dict[str, Any]] = []
    for item in raw_items:
        rep = item.get("repeat")
        if rep is None:
            expanded.append(item)
            continue
        base = {k: v for k, v in item.items() if k != "repeat"}
        if isinstance(rep, int):
            count, var_name, start = rep, "i", 0
        elif isinstance(rep, dict):
            count = int(rep["count"])
            var_name = str(rep.get("index_var", "i"))
            start = int(rep.get("start", 0))
        else:
            raise ValueError(f"Unsupported repeat spec: {rep!r}")
        for idx in range(start, start + count):
            expanded.append(format_index_template(base, var_name, idx))
    return expanded


@dataclass(frozen=True)
class ParameterSpec:
    name: str
    module_group: str
    shape: Tuple[int, ...]
    dtype: str = "bf16"
    role: str = "weight"
    tied_to: Optional[str] = None
    tp_axis: Optional[str] = None  # "col" | "row" | None
    is_expert: bool = False
    trainable: bool = True
    host_only: bool = False
    quant_bits: Optional[int] = None
    quant_group_size: Optional[int] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", tuple(int(d) for d in self.shape))
        object.__setattr__(self, "dtype", normalize_dtype(self.dtype))

    @property
    def numel(self) -> int:
        out = 1
        for d in self.shape:
            out *= d
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "module_group": self.module_group,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "role": self.role,
            "tied_to": self.tied_to,
            "tp_axis": self.tp_axis,
            "is_expert": self.is_expert,
            "trainable": self.trainable,
            "host_only": self.host_only,
            "quant_bits": self.quant_bits,
            "quant_group_size": self.quant_group_size,
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any], dims: Optional[Dict[str, int]] = None) -> "ParameterSpec":
        return cls(
            name=str(raw["name"]),
            module_group=str(raw["module_group"]),
            shape=resolve_shape(raw["shape"], dims),
            dtype=str(raw.get("dtype", "bf16")),
            role=str(raw.get("role", "weight")),
            tied_to=raw.get("tied_to"),
            tp_axis=raw.get("tp_axis"),
            is_expert=bool(raw.get("is_expert", False)),
            trainable=bool(raw.get("trainable", True)),
            host_only=bool(raw.get("host_only", False)),
            quant_bits=raw.get("quant_bits"),
            quant_group_size=raw.get("quant_group_size"),
        )


@dataclass(frozen=True)
class BufferSpec:
    name: str
    module_group: str
    shape: Tuple[int, ...]
    dtype: str = "fp32"
    persistent: bool = True
    host_only: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", tuple(int(d) for d in self.shape))
        object.__setattr__(self, "dtype", normalize_dtype(self.dtype))

    @property
    def numel(self) -> int:
        out = 1
        for d in self.shape:
            out *= d
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "module_group": self.module_group,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "persistent": self.persistent,
            "host_only": self.host_only,
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any], dims: Optional[Dict[str, int]] = None) -> "BufferSpec":
        return cls(
            name=str(raw["name"]),
            module_group=str(raw["module_group"]),
            shape=resolve_shape(raw["shape"], dims),
            dtype=str(raw.get("dtype", "fp32")),
            persistent=bool(raw.get("persistent", True)),
            host_only=bool(raw.get("host_only", False)),
        )


@dataclass(frozen=True)
class ModelManifest:
    """Model-agnostic explicit parameter and persistent buffer manifest."""

    name: str
    parameters: Tuple[ParameterSpec, ...]
    buffers: Tuple[BufferSpec, ...] = ()
    source_files: Tuple[str, ...] = ()
    source_overrides: Tuple[str, ...] = ()
    notes: Tuple[str, ...] = ()
    unknown_items: Tuple[str, ...] = ()

    def module_groups(self) -> List[str]:
        seen: Dict[str, None] = {}
        for p in self.parameters:
            if not p.host_only and p.module_group not in seen:
                seen[p.module_group] = None
        for b in self.buffers:
            if b.persistent and not b.host_only and b.module_group not in seen:
                seen[b.module_group] = None
        return list(seen.keys())

    @cached_property
    def _param_index(self) -> Dict[str, ParameterSpec]:
        return {p.name: p for p in self.parameters}

    def param_map(self) -> Dict[str, ParameterSpec]:
        # Preserve the public mutable snapshot without rebuilding it for each lookup.
        return self._param_index.copy()

    def buffer_map(self) -> Dict[str, BufferSpec]:
        return {b.name: b for b in self.buffers}

    def resolve_owner_param(self, name: str) -> ParameterSpec:
        pmap = self._param_index
        if name not in pmap:
            raise KeyError(f"Parameter {name!r} not found in ModelManifest {self.name!r}")
        cur = pmap[name]
        visited: set[str] = set()
        while cur.tied_to is not None:
            if cur.name in visited:
                raise ValueError(f"Cyclic tied_to chain starting at {name!r}")
            visited.add(cur.name)
            if cur.tied_to not in pmap:
                raise KeyError(f"Tied parameter target {cur.tied_to!r} missing for {cur.name!r}")
            cur = pmap[cur.tied_to]
        return cur

    def summary(self) -> Dict[str, Any]:
        total_params = sum(p.numel for p in self.parameters if p.tied_to is None and not p.host_only)
        host_params = sum(p.numel for p in self.parameters if p.tied_to is None and p.host_only)
        total_buffers = sum(b.numel for b in self.buffers if b.persistent and not b.host_only)
        return {
            "name": self.name,
            "parameter_count": len(self.parameters),
            "unique_device_parameters": sum(1 for p in self.parameters if p.tied_to is None and not p.host_only),
            "buffer_count": len(self.buffers),
            "module_groups": self.module_groups(),
            "device_parameter_elements": total_params,
            "host_only_parameter_elements": host_params,
            "device_buffer_elements": total_buffers,
            "source_files": list(self.source_files),
            "source_overrides": list(self.source_overrides),
            "unknown_items": list(self.unknown_items),
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "parameters": [p.to_dict() for p in self.parameters],
            "buffers": [b.to_dict() for b in self.buffers],
            "source_files": list(self.source_files),
            "source_overrides": list(self.source_overrides),
            "notes": list(self.notes),
            "unknown_items": list(self.unknown_items),
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any], dims: Optional[Dict[str, int]] = None) -> "ModelManifest":
        raw_params = expand_repeated_specs(list(raw.get("parameters", ())))
        raw_bufs = expand_repeated_specs(list(raw.get("buffers", ())))
        return cls(
            name=str(raw["name"]),
            parameters=tuple(ParameterSpec.from_dict(p, dims) for p in raw_params),
            buffers=tuple(BufferSpec.from_dict(b, dims) for b in raw_bufs),
            source_files=tuple(str(x) for x in raw.get("source_files", ())),
            source_overrides=tuple(str(x) for x in raw.get("source_overrides", ())),
            notes=tuple(str(x) for x in raw.get("notes", ())),
            unknown_items=tuple(str(x) for x in raw.get("unknown_items", ())),
        )

    @classmethod
    def from_json(cls, path: Path) -> "ModelManifest":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        dims = {str(k): int(v) for k, v in data.get("dims", {}).items()}
        if "manifest" in data:
            return cls.from_dict(data["manifest"], dims)
        return cls.from_dict(data, dims)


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
    storage_layouts: Tuple[dict, ...] = ()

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
            "storage_layouts": list(self.storage_layouts),
            "entries": [e.to_dict() for e in self.entries[:60]],
            "unknown_items": list(self.unknown_items),
        }


@dataclass(frozen=True)
class PredictionResult:
    schema_version: str
    metric_scope: str
    rank: int
    device_id: int
    framework_profile: Dict[str, Any]
    model_summary: Dict[str, Any]
    plan_summary: Dict[str, Any]
    static_ledger: StaticLedger
    cold_peak: Dict[str, Any]
    steady_peak: Dict[str, Any]
    phase_peaks: Dict[str, Any]
    event_table: List[Dict[str, Any]]
    timeline_curve: List[Dict[str, Any]]
    reserved_lower_bound: Dict[str, Any]
    unknown_items: Tuple[str, ...] = ()

    def to_dict(self, include_events: bool = False) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "schema_version": self.schema_version,
            "metric_scope": self.metric_scope,
            "rank": self.rank,
            "device_id": self.device_id,
            "framework_profile": self.framework_profile,
            "model_summary": self.model_summary,
            "plan_summary": self.plan_summary,
            "static_ledger": self.static_ledger.to_dict(),
            "cold_peak": self.cold_peak,
            "steady_peak": self.steady_peak,
            "phase_peaks": self.phase_peaks,
            "reserved_lower_bound": self.reserved_lower_bound,
            "unknown_items": list(self.unknown_items),
            "event_count": len(self.event_table),
        }
        if include_events:
            data["event_table"] = self.event_table
            data["timeline_curve"] = self.timeline_curve
        return data
