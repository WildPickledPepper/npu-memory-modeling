"""Pure static Python AST fact extractors for open-source modeling_*.py and training scripts."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .source_integrity import read_complete
from .model_config import config_subtree, inspect_bindings, overlay_config, read_model_config
from .source_parameters import parameter_inventory
from .source_layers import constructor_candidates
from .config_source import resolve_config


@dataclass(frozen=True)
class SourceFactReport:
    source_path: str
    module_classes: Tuple[Dict[str, Any], ...]
    init_modules: Tuple[Dict[str, Any], ...]
    forward_ops: Tuple[str, ...]
    config_overrides: Dict[str, int]
    config_keys_accessed: Tuple[str, ...]
    config_bindings: Optional[dict] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_path": self.source_path,
            "module_classes": list(self.module_classes),
            "init_modules": list(self.init_modules),
            "forward_ops": list(self.forward_ops),
            "config_overrides": dict(self.config_overrides),
            "config_keys_accessed": list(self.config_keys_accessed),
            **({"config_bindings": self.config_bindings} if self.config_bindings is not None else {}),
        }


@dataclass(frozen=True)
class TrainingScriptFactReport:
    script_path: str
    framework_calls: Tuple[Dict[str, Any], ...]
    optimizer_calls: Tuple[Dict[str, Any], ...]
    detected_flags: Tuple[str, ...]
    deleted_vars: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "script_path": self.script_path,
            "framework_calls": list(self.framework_calls),
            "optimizer_calls": list(self.optimizer_calls),
            "detected_flags": list(self.detected_flags),
            "deleted_vars": list(self.deleted_vars),
        }


def _eval_int_ast(node: ast.AST) -> Optional[int]:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return int(node.value)
    if isinstance(node, ast.UnaryOp):
        val = _eval_int_ast(node.operand)
        if val is None:
            return None
        if isinstance(node.op, ast.UAdd):
            return val
        if isinstance(node.op, ast.USub):
            return -val
        return None
    if isinstance(node, ast.BinOp):
        left = _eval_int_ast(node.left)
        right = _eval_int_ast(node.right)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.FloorDiv) and right != 0:
            return left // right
    return None


def _attr_chain(node: ast.AST) -> Optional[List[str]]:
    parts: List[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        parts.reverse()
        return parts
    return None


def _unparse(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except Exception:
        return ""


def inspect_modeling_source(source_path: Path, *, model_config: Path | None = None,
                            config_section: str | None = None, config_source: Path | None = None,
                            trainer: Path | None = None, base_model_config: Path | None = None,
                            module_sources=(), weight_dtype: str | None = None) -> SourceFactReport:
    """Extract objective AST facts from modeling_*.py without importing or executing code."""
    raw = read_complete(Path(source_path))
    text = raw.decode("utf-8-sig")
    tree = ast.parse(text, filename=str(source_path))

    if (config_section is not None or config_source or base_model_config or module_sources
            or weight_dtype is not None) and model_config is None:
        raise ValueError("Source binding options require a model config")
    bindings = None
    if model_config:
        config, digest = read_model_config(model_config)
        if base_model_config:
            base, base_digest = read_model_config(base_model_config)
            original = config_subtree(base, config_section)
            config = overlay_config(base, config)
        config = config_subtree(config, config_section)
        bindings = inspect_bindings(tree, raw, model_config, config, digest, config_section)
        if base_model_config:
            bindings["base_config"] = dict(file=base_model_config.name, sha256=base_digest,
                                           overridden_keys=sorted(k for k in config if k not in original
                                                                  or config[k] != original[k]))
        fields, trace = resolve_config(tree, source_path, config, config_source, trainer)
        if trace:
            bindings["configuration_source"] = trace
            bindings["review"].extend(trace["review"])
        for key, record in bindings["fields"].items():
            if key in fields:
                record["effective_value"] = fields[key]
        if trace:
            bindings["review"] = [
                item for item in bindings["review"]
                if item["reason"] != "missing_from_json" or item["field"] not in fields]
        constructor_candidates(tree, fields, bindings, config_section)
        modules = []
        for path in dict.fromkeys(module_sources):
            data = read_complete(path)
            module = ast.parse(data.decode("utf-8-sig"), filename=str(path))
            extra = inspect_bindings(module, data, model_config, config, digest, config_section)
            constructor_candidates(module, fields, extra, config_section)
            modules.append(dict(file=path.name, source_sha256=extra["source_sha256"],
                                factory_candidates=extra["factory_candidates"], review=extra["review"]))
        if modules:
            bindings["module_sources"] = modules
        bindings["parameter_inventory"] = parameter_inventory(
            tree, config, fields, bindings, modules, weight_dtype, trainer)
        bindings["review"].sort(key=lambda r: r["line"])
    classes: List[Dict[str, Any]] = []
    init_modules: List[Dict[str, Any]] = []
    forward_ops: set[str] = set()
    overrides: Dict[str, int] = {}
    config_keys: set[str] = set()

    layer_call_names = {
        "Linear",
        "Embedding",
        "Conv1d",
        "Conv2d",
        "BatchNorm2d",
        "LayerNorm",
        "RMSNorm",
        "Parameter",
        "register_buffer",
    }

    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            classes.append({
                "name": node.name,
                "bases": [_unparse(b) for b in node.bases],
                "line": node.lineno,
            })
            if "rmsnorm" in node.name.lower():
                seg = ast.get_source_segment(text, node) or ""
                if ".float()" in seg or "float32" in seg:
                    forward_ops.add("rmsnorm_fp32_upcast")

        elif isinstance(node, ast.Attribute):
            chain = _attr_chain(node)
            if chain and chain[0] in ("config", "cfg") and len(chain) >= 2:
                config_keys.add(".".join(chain[1:]))
            elif chain and len(chain) >= 3 and chain[0] == "self" and chain[1] in ("config", "cfg"):
                config_keys.add(".".join(chain[2:]))

        elif isinstance(node, ast.Assign):
            val = _eval_int_ast(node.value)
            for tgt in node.targets:
                chain = _attr_chain(tgt)
                if val is not None and chain and ("config" in chain or "cfg" in chain):
                    key = ".".join(chain[chain.index("text_config") :] if "text_config" in chain else chain[-1:])
                    overrides[key] = val
                if isinstance(node.value, ast.Call):
                    c_chain = _attr_chain(node.value.func)
                    fname = c_chain[-1] if c_chain else ""
                    if fname in layer_call_names and chain:
                        init_modules.append({
                            "attr": ".".join(chain),
                            "kind": fname,
                            "args": [_unparse(a) for a in node.value.args],
                            "kwargs": {kw.arg: _unparse(kw.value) for kw in node.value.keywords if kw.arg},
                            "line": node.lineno,
                        })

        elif isinstance(node, ast.Call):
            chain = _attr_chain(node.func)
            fname = chain[-1] if chain else ""
            if fname in ("grouped_matmul", "npu_grouped_matmul", "gmm"):
                forward_ops.add("grouped_matmul")
            if "chunk_gated_delta_rule" in fname or "gated_delta" in fname:
                forward_ops.add("gated_delta_rule")
            if "chunkloss" in fname.lower() or "chunk_loss" in fname.lower():
                forward_ops.add("chunked_loss")
            if "checkpoint" in fname.lower():
                forward_ops.add("gradient_checkpointing")
            if fname == "softmax":
                if any((kw.arg == "dtype" and "float32" in _unparse(kw.value)) for kw in node.keywords):
                    forward_ops.add("softmax_fp32_upcast")
                else:
                    forward_ops.add("softmax")
            if fname == "float":
                forward_ops.add("tensor_float32_upcast")
            if fname == "to":
                if any("float32" in _unparse(a) for a in node.args):
                    forward_ops.add("tensor_float32_upcast")
            if fname in ("ReLU", "relu") and any(kw.arg == "inplace" and _unparse(kw.value) == "True" for kw in node.keywords):
                forward_ops.add("inplace_relu")
            if fname == "register_buffer" and len(node.args) >= 2:
                init_modules.append({
                    "attr": _unparse(node.args[0]),
                    "kind": "register_buffer",
                    "args": [_unparse(a) for a in node.args[1:]],
                    "kwargs": {kw.arg: _unparse(kw.value) for kw in node.keywords if kw.arg},
                    "line": node.lineno,
                })

        elif isinstance(node, ast.Name) and node.id in ("hc_count", "hyper_connection"):
            forward_ops.add("hyper_connection")

    return SourceFactReport(
        source_path=str(source_path),
        module_classes=tuple(classes),
        init_modules=tuple(init_modules),
        forward_ops=tuple(sorted(forward_ops)),
        config_overrides=overrides,
        config_keys_accessed=tuple(sorted(bindings["fields"] if bindings else config_keys)),
        config_bindings=bindings,
    )


def inspect_training_script(script_path: Path) -> TrainingScriptFactReport:
    """Extract objective framework/training protocol facts from a Python training script via AST."""
    text = read_complete(Path(script_path)).decode("utf-8-sig")
    tree = ast.parse(text, filename=str(script_path))

    fw_calls: List[Dict[str, Any]] = []
    opt_calls: List[Dict[str, Any]] = []
    flags: set[str] = set()
    deleted: List[str] = []

    fw_names = {
        "fully_shard",
        "CPUOffloadPolicy",
        "MixedPrecisionPolicy",
        "DistributedDataParallel",
        "DistributedDataParallel as DDP",
        "DDP",
        "FullyShardedDataParallel",
        "FSDP",
        "Accelerator",
        "initialize",
        "init_device_mesh",
        "parallelize_module",
        "shard_mlp",
    }
    opt_names = {"AdamW", "SGD", "Adam"}

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            chain = _attr_chain(node.func)
            fname = chain[-1] if chain else ""
            if fname in fw_names:
                fw_calls.append({
                    "call": ".".join(chain or []),
                    "args": [_unparse(a) for a in node.args],
                    "kwargs": {kw.arg: _unparse(kw.value) for kw in node.keywords if kw.arg},
                    "line": node.lineno,
                })
                for kw in node.keywords:
                    if kw.arg == "gradient_as_bucket_view":
                        flags.add(f"ddp_gradient_as_bucket_view={_unparse(kw.value)}")
                    elif kw.arg == "sharding_strategy":
                        flags.add(f"fsdp1_sharding_strategy={_unparse(kw.value)}")
                    elif kw.arg == "reshard_after_forward":
                        flags.add(f"reshard_after_forward={_unparse(kw.value)}")
            if fname in opt_names:
                opt_calls.append({
                    "call": ".".join(chain or []),
                    "kwargs": {kw.arg: _unparse(kw.value) for kw in node.keywords if kw.arg},
                    "line": node.lineno,
                })
            if fname == "gradient_checkpointing_enable":
                flags.add("gradient_checkpointing_enable")
            if fname == "zero_grad":
                kw_map = {kw.arg: _unparse(kw.value) for kw in node.keywords if kw.arg}
                value = kw_map.get("set_to_none", _unparse(node.args[0]) if node.args else "unknown")
                flags.add(f"zero_grad(set_to_none={value})")
            if fname == "cross_entropy":
                flags.add("cross_entropy")
            if fname == "prepare" and chain and "accelerator" in chain[0].lower():
                flags.add("huggingface_accelerate_prepare")
            for kw in node.keywords:
                if kw.arg in ("attn_implementation", "experts_implementation", "dtype", "torch_dtype"):
                    flags.add(f"{kw.arg}={_unparse(kw.value)}")

        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value
            if val in (
                "--use-distributed-optimizer",
                "--tensor-model-parallel-size",
                "--pipeline-model-parallel-size",
                "--context-parallel-size",
                "--expert-model-parallel-size",
                "--bf16",
                "--use-flash-attn",
                "--sequence-parallel",
            ):
                flags.add(f"cli_flag:{val}")

        elif isinstance(node, ast.Delete):
            for tgt in node.targets:
                s = _unparse(tgt)
                if s:
                    deleted.append(s)

    return TrainingScriptFactReport(
        script_path=str(script_path),
        framework_calls=tuple(fw_calls),
        optimizer_calls=tuple(opt_calls),
        detected_flags=tuple(sorted(flags)),
        deleted_vars=tuple(deleted),
    )
