"""Offline, reproducible facts. Never import or execute the target code."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

from .framework_spec import _digest, _file
from .schema import normalize_dtype


_UNKNOWN = object()
_FIELDS = {
    "world_size", "fsdp_size", "tp_size", "pp_size", "cp_size", "ep_size",
    "grad_accum_steps", "zero_grad_set_to_none", "reshard_after_forward",
    "weight_dtype", "compute_dtype", "master_dtype", "moment_dtype", "grad_dtype",
    "reduce_dtype", "cpu_offload_params", "cpu_offload_optimizer", "amsgrad",
    "bwd_prefetch", "fwd_prefetch", "async_reduce_scatter_overlap",
}
_ALIASES = {
    "gradient_accumulation_steps": "grad_accum_steps",
    "tensor_model_parallel_size": "tp_size", "pipeline_model_parallel_size": "pp_size",
    "context_parallel_size": "cp_size", "expert_model_parallel_size": "ep_size",
}


def scalar(node, env):
    """Evaluate a small scalar language; unresolved is distinct from False, 0 and None."""
    if isinstance(node, ast.Constant) and type(node.value) in (bool, int, str, type(None)):
        return node.value
    if isinstance(node, (ast.Name, ast.Attribute)):
        name = ast.unparse(node)
        if name.startswith("torch."):
            try:
                return normalize_dtype(name)
            except ValueError:
                pass
        return env.get(name, _UNKNOWN)
    if isinstance(node, ast.BinOp):
        a, b = scalar(node.left, env), scalar(node.right, env)
        if type(a) is int and type(b) is int and max(a.bit_length(), b.bit_length()) <= 64:
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, ast.FloorDiv) and b:
                return a // b
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        a, b = scalar(node.left, env), scalar(node.comparators[0], env)
        if a is not _UNKNOWN and b is not _UNKNOWN:
            if isinstance(node.ops[0], ast.Eq):
                return a == b
            if isinstance(node.ops[0], ast.NotEq):
                return a != b
    if isinstance(node, ast.IfExp):
        test = scalar(node.test, env)
        if type(test) is bool:
            return scalar(node.body if test else node.orelse, env)
    return _UNKNOWN


def _trainer(body, env, put, review, zero_defaults):
    """Only fold straight-line statements in the selected entry point."""
    for stmt in body:
        if isinstance(stmt, ast.If):
            test = scalar(stmt.test, env)
            if type(test) is bool:
                _trainer(stmt.body if test else stmt.orelse, env, put, review, zero_defaults)
                continue
        if isinstance(stmt, (ast.If, ast.For, ast.While, ast.With, ast.Try, ast.Match)):
            review.append(f"line {stmt.lineno}: unresolved {type(stmt).__name__}; inspect active calls")
            for n in ast.walk(stmt):
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                    env.pop(n.id, None)
            continue
        if isinstance(stmt, (ast.Return, ast.Raise)):
            break
        if not isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.Expr)):
            continue
        node = stmt.value
        if isinstance(node, ast.Call):
            fn = ast.unparse(node.func).split(".")[-1]
            kwargs = {k.arg: scalar(k.value, env) for k in node.keywords}
            if fn == "zero_grad":
                value = scalar(node.args[0], env) if node.args else kwargs.get("set_to_none", _UNKNOWN)
                if not node.args and "set_to_none" not in kwargs and None not in kwargs and len(zero_defaults) == 1:
                    value, source = zero_defaults[0]
                    put("zero_grad_set_to_none", value, f"{node.lineno} via {source}")
                else:
                    put("zero_grad_set_to_none", value, node.lineno)
            elif fn in ("fully_shard", "MixedPrecisionPolicy", "AdamW", "Adam"):
                mapping = {"reshard_after_forward": "reshard_after_forward"} if fn == "fully_shard" else (
                    {"param_dtype": "compute_dtype", "reduce_dtype": "reduce_dtype"}
                    if fn == "MixedPrecisionPolicy" else {"amsgrad": "amsgrad"}
                )
                for key, field in mapping.items():
                    if key in kwargs:
                        put(field, kwargs[key], node.lineno)
                if None in kwargs:
                    review.append(f"line {node.lineno}: {fn} uses **kwargs")
        targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target] if isinstance(stmt, ast.AnnAssign) else []
        for target in targets:
            if isinstance(target, (ast.Name, ast.Attribute)):
                env[ast.unparse(target)] = scalar(node, env)


def _zero_precision(config, defaults, selectors, lock, review, derived):
    """Resolve the standard ZeRO BF16 path only when the implementation supports it."""
    zero = config.get("zero_optimization")
    if not isinstance(zero, dict):
        return
    stage = zero.get("stage")
    if type(stage) is not int or stage not in (1, 2, 3):
        review.append("zero_optimization.stage: resolve the active optimizer")
        return
    lock("sharding_strategy", f"zero{stage}", "config:zero_optimization.stage")
    if "overlap_comm" in zero:
        lock("async_reduce_scatter_overlap", zero["overlap_comm"], "config:zero_optimization.overlap_comm")
    bf = config.get("bf16", {})
    if not isinstance(bf, dict) or bf.get("enabled") is not True:
        review.append("ZeRO: resolve precision configuration")
        return
    for key in ("bf16_master_weights_and_grads", "bf16_optimizer_states"):
        candidates = defaults.get(key, [])
        if key in bf:
            value, ref = bf[key], f"config:bf16.{key}"
        elif len(candidates) == 1:
            value, ref = candidates[0]
        else:
            review.append(f"bf16.{key}: missing or ambiguous source default")
            continue
        if type(value) is not bool:
            review.append(f"bf16.{key}: not a resolved boolean")
            continue
        derived[key] = {"value": value, "source": ref}
    if not all(k in derived for k in ("bf16_master_weights_and_grads", "bf16_optimizer_states")):
        return
    if (derived["bf16_master_weights_and_grads"]["value"] or derived["bf16_optimizer_states"]["value"]
            or config.get("fp16", {}).get("enabled") or zero.get("offload_optimizer")):
        review.append("ZeRO: verify nonstandard master/optimizer dtype and placement")
        return
    if len(selectors) != 1:
        review.append("master_dtype: need the active _configure_master_weights implementation")
        return
    lock("master_dtype", "fp32", selectors[0])
    # This is a constraint on the standard Adam path, not a rule about all optimizers.
    optimizer = config.get("optimizer")
    if isinstance(optimizer, dict):
        optimizer = optimizer.get("type")
    if optimizer in ("Adam", "AdamW"):
        lock("moment_dtype", "fp32", "standard ZeRO Adam: FP32 master and bf16_optimizer_states=False")
    else:
        review.append("moment_dtype: identify the actual optimizer and its state initializer")


def extract_facts(root: Path, *, config=None, trainer=None, entry=None, sources=(), zero_grad_owner=None) -> dict:
    request = dict(config=config, trainer=trainer, entry=entry, sources=list(sources), zero_grad_owner=zero_grad_owner)
    files, locked, review, derived = {}, {}, [], {}
    defaults, selectors, sites, zero_defaults = {}, [], [], []

    def read(name):
        data = _file(root, name).read_bytes()
        files[name] = hashlib.sha256(data).hexdigest()
        return data

    def lock(key, value, source):
        if value is _UNKNOWN or value in (None, "auto"):
            review.append(f"{key}: not resolved at {source}")
            return
        if key.endswith("_dtype"):
            value = normalize_dtype(value)
        elif key != "sharding_strategy":
            kind = int if key in ("fwd_prefetch", "bwd_prefetch") or key.endswith(("_size", "_steps")) else bool
            if type(value) is not kind:
                raise ValueError(f"{key}: expected {kind.__name__} at {source}")
        if key in locked and locked[key]["value"] != value:
            raise ValueError(f"Conflicting facts for {key}: {locked[key]} vs {source}={value}")
        locked.setdefault(key, {"value": value, "sources": []})["sources"].append(source)

    cfg = json.loads(read(config)) if config else {}
    if not isinstance(cfg, dict):
        raise ValueError("Resolved training config must be a JSON object")
    for key, value in cfg.items():
        field = _ALIASES.get(key, key)
        if field in _FIELDS:
            lock(field, value, f"{config}:{key}")
    if isinstance(cfg.get("optimizer"), str) and cfg["optimizer"] in {
        "adamw_fused", "adamw_single", "adamw_foreach", "sgd", "adafactor"
    }:
        locked["optimizer"] = {"value": cfg["optimizer"], "sources": [f"{config}:optimizer"]}
    if cfg.get("optimizer") is not None and "optimizer" not in locked:
        review.append("optimizer: verify the actual implementation, fusion and foreach settings")
    env = {f"{prefix}.{k}": v for prefix in ("config", "cfg", "self.config")
           for k, v in cfg.items() if type(v) in (int, str, bool)}
    if type(cfg.get("data_parallel_size")) is int:
        env["self.data_parallel_size"] = cfg["data_parallel_size"]
    for name in request["sources"]:
        tree = ast.parse(read(name))
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Constant):
                if any(isinstance(t, ast.Name) and t.id in ("VERSION", "__version__") for t in stmt.targets):
                    derived[f"{name}:version"] = {"value": stmt.value.value, "source": f"{name}:{stmt.lineno}"}
            if isinstance(stmt, ast.ClassDef) and stmt.name == zero_grad_owner:
                for method in stmt.body:
                    if isinstance(method, ast.FunctionDef) and method.name == "zero_grad":
                        args = method.args
                        pairs = list(zip(reversed(args.posonlyargs + args.args), reversed(args.defaults)))
                        for arg, default in pairs + list(zip(args.kwonlyargs, args.kw_defaults)):
                            if arg.arg == "set_to_none" and type(scalar(default, {})) is bool:
                                zero_defaults.append((scalar(default, {}), f"{name}:{method.lineno}"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == "DeepSpeedBF16Config":
                for field in node.body:
                    if isinstance(field, ast.AnnAssign) and isinstance(field.target, ast.Name):
                        defaults.setdefault(field.target.id, []).append(
                            (scalar(field.value, {}), f"{name}:{field.lineno}"))
            if isinstance(node, ast.FunctionDef) and node.name == "_configure_master_weights":
                # Require the exact guarded return chain, not a stray float32 constant.
                tail = node.body[-1]
                if isinstance(tail, ast.If) and len(tail.orelse) == 1 and isinstance(tail.orelse[0], ast.If):
                    second = tail.orelse[0]
                    if (ast.unparse(tail.test) == "self.fp16_master_weights_and_gradients"
                            and ast.unparse(second.test) == "self.bf16_master_weights_and_gradients"
                            and len(second.orelse) == 1 and ast.unparse(second.orelse[0]) == "return torch.float32"):
                        selectors.append(f"{name}:{second.orelse[0].lineno}")
            if not isinstance(node, ast.Call):
                continue
            fn = ast.unparse(node.func).split(".")[-1]
            if fn in ("fully_shard", "release", "all_gather", "reduce_scatter", "all_reduce", "wait_event",
                      "zero_grad", "add_sub_device_mesh", "finalize_backward", "reshard"):
                sites.append({"file": name, "line": node.lineno, "call": fn})
            if fn == "add_sub_device_mesh" and any(scalar(a, {}) == "dp_fsdp" for a in node.args):
                expr = next((a.value for a in node.keywords if a.arg == "flatten"), None)
                value = scalar(expr, env)
                if type(value) is bool and "dp_fsdp.flatten" not in derived:
                    derived["dp_fsdp.flatten"] = {"value": value, "source": f"{name}:{node.lineno}"}
                else:
                    review.append(f"{name}:{node.lineno}: resolve active dp_fsdp.flatten branch")
                review.append("Trace dp_fsdp mesh to active collective and check last reference to its output")
    if trainer:
        body = ast.parse(read(trainer)).body
        if entry:
            funcs = [n for n in body if isinstance(n, ast.FunctionDef) and n.name == entry]
            if len(funcs) != 1:
                raise ValueError(f"Expected one top-level function {entry!r} in {trainer}")
            body = funcs[0].body
        _trainer(body, dict(env), lambda k, v, line: lock(k, v, f"{trainer}:{line}"), review, zero_defaults)
    _zero_precision(cfg, defaults, selectors, lock, review, derived)
    questions = {_digest([files, question]): question for question in review}
    return {"schema_version": "mempred-facts-v1", "request": request, "files": files, "questions": questions,
            "locked": locked, "derived": derived, "sites": sites, "review": list(questions.values())}


def pending_questions(report: dict, audit: dict) -> list[str]:
    """Only bound, reviewed claims may answer questions for this exact source set."""
    remaining = dict(report["questions"])
    for item in audit.get("evidence", {}).values():
        if item["status"] not in ("source_verified", "config_verified"):
            continue
        ids = item.get("resolves", [])
        if not isinstance(ids, list) or any(not isinstance(q, str) or q not in report["questions"] for q in ids):
            raise ValueError("Stale or unknown review question")
        if ids and report["files"].get(item["file"]) != audit["source_hashes"][item["file"]]:
            raise ValueError("Resolution must cite an indexed fact source with the same digest")
        for question in ids:
            remaining.pop(question, None)
    return list(remaining.values())


def verify_facts(report: dict, root: Path) -> dict:
    fresh = extract_facts(root, **report["request"])
    if not fresh["files"] or json.dumps(fresh, sort_keys=True) != json.dumps(report, sort_keys=True):
        raise ValueError("Fact report or source changed; extract facts again")
    return fresh


def apply_facts(raw: dict, report: dict) -> dict:
    """Fill absent plan fields before dataclass defaults; never silently replace a conflict."""
    result = dict(raw)
    for field, fact in report["locked"].items():
        if field in raw:
            value = normalize_dtype(raw[field]) if field.endswith("_dtype") else raw[field]
            if type(value) is not type(fact["value"]) or value != fact["value"]:
                raise ValueError(f"Locked fact conflict: {field}={value!r}, expected {fact}")
        result[field] = fact["value"]
    stage = result.get("sharding_strategy", "")
    profile = result.get("framework_profile", "")
    if profile.startswith("deepspeed_zero") and stage and profile != f"deepspeed_{stage}":
        raise ValueError(f"Conflicting ZeRO profile and strategy: {profile}, {stage}")
    return result
