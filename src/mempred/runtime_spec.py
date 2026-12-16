"""Composable declarative RuntimeSpec primitives for model- and framework-agnostic runtime modeling."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Tuple, Union

from .schema import ParameterSpec, eval_dim_expr, normalize_dtype

_VALID_MATCH_FIELDS = ("name", "module_group", "role")
_VALID_SHARD_MODES = ("auto", "replicated", "fsdp")
_VALID_OPT_TEMP_MODES = (
    "auto",
    "foreach_1x",
    "single_per_param",
    "flat_single_2x_plus_fp32_grad",
    "fused_0x",
)
_VALID_HOOK_PHASES = (
    "init",
    "pre_forward",
    "post_forward",
    "pre_backward",
    "post_backward",
    "final_callback",
    "optimizer_step",
    "zero_grad",
)
_VALID_RELEASE_POINTS = (
    "immediate",
    "post_forward",
    "post_backward",
    "final_callback",
    "optimizer_step",
    "zero_grad",
    "resident",
)


def _match_pattern(pattern: str, text: str) -> bool:
    pat = pattern.strip()
    if pat in ("*", ".*"):
        return True
    if any(ch in pat for ch in ".^$*+?{}[]\\|()"):
        try:
            if re.search(pat, text) is not None:
                return True
        except re.error:
            pass
    return pat in text


@dataclass(frozen=True)
class ShardingRule:
    """Declarative parameter-level TP/EP/FSDP sharding rule."""

    pattern: str
    match_field: str = "name"  # "name" | "module_group" | "role"
    tp_size: Optional[int] = None
    ep_size: Optional[int] = None
    shard_divisor_override: Optional[int] = None

    def __post_init__(self) -> None:
        if self.match_field not in _VALID_MATCH_FIELDS:
            raise ValueError(f"ShardingRule.match_field must be one of {_VALID_MATCH_FIELDS}, got {self.match_field!r}")
        for k in ("tp_size", "ep_size", "shard_divisor_override"):
            v = getattr(self, k)
            if v is not None and int(v) <= 0:
                raise ValueError(f"ShardingRule.{k} must be > 0, got {v!r}")

    def matches(self, p: ParameterSpec) -> bool:
        val = getattr(p, self.match_field)
        return _match_pattern(self.pattern, str(val))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pattern": self.pattern,
            "match_field": self.match_field,
            "tp_size": self.tp_size,
            "ep_size": self.ep_size,
            "shard_divisor_override": self.shard_divisor_override,
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "ShardingRule":
        return cls(
            pattern=str(raw["pattern"]),
            match_field=str(raw.get("match_field", "name")),
            tp_size=int(raw["tp_size"]) if raw.get("tp_size") is not None else None,
            ep_size=int(raw["ep_size"]) if raw.get("ep_size") is not None else None,
            shard_divisor_override=(
                int(raw["shard_divisor_override"]) if raw.get("shard_divisor_override") is not None else None
            ),
        )


@dataclass(frozen=True)
class ResidentBufferSpec:
    """Persistent framework/runtime buffer resident on device across steps (Y6_other_buffer)."""

    name: str
    nbytes: int
    category: str = "other_buffer"
    dtype: str = "uint8"
    reason: str = "declared_runtime_buffer"

    def __post_init__(self) -> None:
        if int(self.nbytes) < 0:
            raise ValueError(f"ResidentBufferSpec.nbytes must be >= 0, got {self.nbytes!r}")
        object.__setattr__(self, "nbytes", int(self.nbytes))
        object.__setattr__(self, "dtype", normalize_dtype(self.dtype))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "ResidentBufferSpec":
        return cls(
            name=str(raw["name"]),
            nbytes=int(raw["nbytes"]),
            category=str(raw.get("category", "other_buffer")),
            dtype=str(raw.get("dtype", "uint8")),
            reason=str(raw.get("reason", "declared_runtime_buffer")),
        )


@dataclass(frozen=True)
class CustomRuntimeHook:
    """Declarative off-graph runtime allocation/release hook for unseen or custom trainers."""

    name: str
    phase: str
    nbytes: Union[int, str]
    module_pattern: str = "*"
    category: str = "workspace"
    dtype: str = "uint8"
    release_at: str = "immediate"

    def __post_init__(self) -> None:
        if self.phase not in _VALID_HOOK_PHASES:
            raise ValueError(f"CustomRuntimeHook.phase must be one of {_VALID_HOOK_PHASES}, got {self.phase!r}")
        if self.release_at not in _VALID_RELEASE_POINTS:
            raise ValueError(f"CustomRuntimeHook.release_at must be one of {_VALID_RELEASE_POINTS}, got {self.release_at!r}")
        object.__setattr__(self, "dtype", normalize_dtype(self.dtype))
        if isinstance(self.nbytes, int) and not isinstance(self.nbytes, bool):
            if self.nbytes < 0:
                raise ValueError(f"CustomRuntimeHook.nbytes must be >= 0, got {self.nbytes}")
        elif not isinstance(self.nbytes, str) or not self.nbytes.strip():
            raise ValueError(f"CustomRuntimeHook.nbytes must be non-negative int or symbolic str, got {self.nbytes!r}")

    def matches_module(self, module_name: str) -> bool:
        return _match_pattern(self.module_pattern, module_name)

    def eval_nbytes(self, env: Dict[str, int]) -> int:
        val = eval_dim_expr(self.nbytes, env)
        if val < 0:
            raise ValueError(f"CustomRuntimeHook {self.name!r} evaluated to negative bytes: {val}")
        return int(val)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "CustomRuntimeHook":
        nbytes_raw = raw["nbytes"]
        nbytes_val: Union[int, str] = int(nbytes_raw) if isinstance(nbytes_raw, int) else str(nbytes_raw)
        return cls(
            name=str(raw["name"]),
            phase=str(raw["phase"]),
            nbytes=nbytes_val,
            module_pattern=str(raw.get("module_pattern", "*")),
            category=str(raw.get("category", "workspace")),
            dtype=str(raw.get("dtype", "uint8")),
            release_at=str(raw.get("release_at", "immediate")),
        )


@dataclass(frozen=True)
class RuntimeSpec:
    """Declarative framework/runtime contract composable via JSON with zero empirical constants."""

    profile_id: str = "custom"
    framework: str = "custom"
    version: str = "user_defined"
    source_references: Tuple[str, ...] = ()
    semantics_notes: str = ""

    # Composable sharding & gradient persistence rules
    param_shard_mode: str = "auto"  # "auto" | "replicated" | "fsdp"
    grad_shard_mode: str = "auto"  # "auto" | "replicated" | "fsdp"
    opt_shard_mode: str = "auto"  # "auto" | "replicated" | "fsdp"
    persistent_grad_buffer: Optional[bool] = None
    separate_param_grad_copy: bool = False

    # Collectives & forward/backward retention rules
    keep_comm_buffer_on_noreshard: bool = False
    release_backward_ag_after_copy: Optional[bool] = None
    defer_dp_allreduce_to_root: Optional[bool] = None
    optimizer_temp_mode: str = "auto"  # "auto" | "foreach_1x" | "single_per_param" | "flat_single_2x_plus_fp32_grad" | "fused_0x"

    # Fine-grained TP / resident buffers / custom lifecycle hooks
    tp_default_all_params: bool = True
    tp_rules: Tuple[ShardingRule, ...] = ()
    resident_buffers: Tuple[ResidentBufferSpec, ...] = ()
    custom_hooks: Tuple[CustomRuntimeHook, ...] = ()

    def __post_init__(self) -> None:
        for field in ("release_backward_ag_after_copy", "defer_dp_allreduce_to_root"):
            value = getattr(self, field)
            if value is not None and not isinstance(value, bool):
                raise ValueError(f"{field} must be a boolean or null")
        if self.param_shard_mode not in _VALID_SHARD_MODES:
            raise ValueError(f"Unsupported param_shard_mode: {self.param_shard_mode!r}")
        if self.grad_shard_mode not in _VALID_SHARD_MODES:
            raise ValueError(f"Unsupported grad_shard_mode: {self.grad_shard_mode!r}")
        if self.opt_shard_mode not in _VALID_SHARD_MODES:
            raise ValueError(f"Unsupported opt_shard_mode: {self.opt_shard_mode!r}")
        if self.optimizer_temp_mode not in _VALID_OPT_TEMP_MODES:
            raise ValueError(f"Unsupported optimizer_temp_mode: {self.optimizer_temp_mode!r}")
        object.__setattr__(self, "source_references", tuple(str(x) for x in self.source_references))
        object.__setattr__(self, "tp_rules", tuple(self.tp_rules))
        object.__setattr__(self, "resident_buffers", tuple(self.resident_buffers))
        object.__setattr__(self, "custom_hooks", tuple(self.custom_hooks))

    def effective_tp_for_param(self, p: ParameterSpec, global_tp: int) -> int:
        if global_tp <= 1 and not any(r.tp_size is not None for r in self.tp_rules):
            return 1
        for rule in self.tp_rules:
            if rule.tp_size is not None and rule.matches(p):
                return int(rule.tp_size)
        if not self.tp_default_all_params:
            return 1
        return global_tp if p.tp_axis is not None else 1

    def effective_ep_for_param(self, p: ParameterSpec, global_ep: int) -> int:
        for rule in self.tp_rules:
            if rule.ep_size is not None and rule.matches(p):
                return int(rule.ep_size)
        return global_ep if p.is_expert else 1

    def shard_divisor_override_for_param(self, p: ParameterSpec) -> Optional[int]:
        for rule in self.tp_rules:
            if rule.shard_divisor_override is not None and rule.matches(p):
                return int(rule.shard_divisor_override)
        return None

    def effective_persistent_grad_buffer(self, cpu_offload_params: bool, zero_grad_set_to_none: bool) -> bool:
        if cpu_offload_params:
            return False
        # In-place zeroing retains .grad even without a framework-owned bucket.
        return not zero_grad_set_to_none or bool(self.persistent_grad_buffer)

    def merge_overlay(self, overlay: Optional["RuntimeSpec"]) -> "RuntimeSpec":
        """Overlay non-default declarative fields from `overlay` onto this RuntimeSpec preset."""
        if overlay is None:
            return self
        return RuntimeSpec(
            profile_id=overlay.profile_id if overlay.profile_id != "custom" else self.profile_id,
            framework=overlay.framework if overlay.framework != "custom" else self.framework,
            version=overlay.version if overlay.version != "user_defined" else self.version,
            source_references=overlay.source_references or self.source_references,
            semantics_notes=overlay.semantics_notes or self.semantics_notes,
            param_shard_mode=overlay.param_shard_mode if overlay.param_shard_mode != "auto" else self.param_shard_mode,
            grad_shard_mode=overlay.grad_shard_mode if overlay.grad_shard_mode != "auto" else self.grad_shard_mode,
            opt_shard_mode=overlay.opt_shard_mode if overlay.opt_shard_mode != "auto" else self.opt_shard_mode,
            persistent_grad_buffer=(
                overlay.persistent_grad_buffer
                if overlay.persistent_grad_buffer is not None
                else self.persistent_grad_buffer
            ),
            separate_param_grad_copy=overlay.separate_param_grad_copy or self.separate_param_grad_copy,
            keep_comm_buffer_on_noreshard=overlay.keep_comm_buffer_on_noreshard or self.keep_comm_buffer_on_noreshard,
            release_backward_ag_after_copy=(
                overlay.release_backward_ag_after_copy
                if overlay.release_backward_ag_after_copy is not None
                else self.release_backward_ag_after_copy
            ),
            defer_dp_allreduce_to_root=(
                overlay.defer_dp_allreduce_to_root
                if overlay.defer_dp_allreduce_to_root is not None
                else self.defer_dp_allreduce_to_root
            ),
            optimizer_temp_mode=(
                overlay.optimizer_temp_mode if overlay.optimizer_temp_mode != "auto" else self.optimizer_temp_mode
            ),
            tp_default_all_params=overlay.tp_default_all_params and self.tp_default_all_params,
            tp_rules=overlay.tp_rules if overlay.tp_rules else self.tp_rules,
            resident_buffers=self.resident_buffers + overlay.resident_buffers,
            custom_hooks=self.custom_hooks + overlay.custom_hooks,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "framework": self.framework,
            "version": self.version,
            "source_references": list(self.source_references),
            "semantics_notes": self.semantics_notes,
            "param_shard_mode": self.param_shard_mode,
            "grad_shard_mode": self.grad_shard_mode,
            "opt_shard_mode": self.opt_shard_mode,
            "persistent_grad_buffer": self.persistent_grad_buffer,
            "separate_param_grad_copy": self.separate_param_grad_copy,
            "keep_comm_buffer_on_noreshard": self.keep_comm_buffer_on_noreshard,
            "release_backward_ag_after_copy": self.release_backward_ag_after_copy,
            "defer_dp_allreduce_to_root": self.defer_dp_allreduce_to_root,
            "optimizer_temp_mode": self.optimizer_temp_mode,
            "tp_default_all_params": self.tp_default_all_params,
            "tp_rules": [r.to_dict() for r in self.tp_rules],
            "resident_buffers": [b.to_dict() for b in self.resident_buffers],
            "custom_hooks": [h.to_dict() for h in self.custom_hooks],
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "RuntimeSpec":
        return cls(
            profile_id=str(raw.get("profile_id", "custom")),
            framework=str(raw.get("framework", "custom")),
            version=str(raw.get("version", "user_defined")),
            source_references=tuple(str(x) for x in raw.get("source_references", ())),
            semantics_notes=str(raw.get("semantics_notes", "")),
            param_shard_mode=str(raw.get("param_shard_mode", "auto")),
            grad_shard_mode=str(raw.get("grad_shard_mode", "auto")),
            opt_shard_mode=str(raw.get("opt_shard_mode", "auto")),
            persistent_grad_buffer=raw.get("persistent_grad_buffer"),
            separate_param_grad_copy=bool(raw.get("separate_param_grad_copy", False)),
            keep_comm_buffer_on_noreshard=bool(raw.get("keep_comm_buffer_on_noreshard", False)),
            release_backward_ag_after_copy=raw.get("release_backward_ag_after_copy"),
            defer_dp_allreduce_to_root=raw.get("defer_dp_allreduce_to_root"),
            optimizer_temp_mode=str(raw.get("optimizer_temp_mode", "auto")),
            tp_default_all_params=bool(raw.get("tp_default_all_params", True)),
            tp_rules=tuple(ShardingRule.from_dict(r) for r in raw.get("tp_rules", ())),
            resident_buffers=tuple(ResidentBufferSpec.from_dict(b) for b in raw.get("resident_buffers", ())),
            custom_hooks=tuple(CustomRuntimeHook.from_dict(h) for h in raw.get("custom_hooks", ())),
        )
