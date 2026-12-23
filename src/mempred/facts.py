"""Offline, reproducible facts. Never import or execute the target code."""

from __future__ import annotations

import ast
import hashlib
import json
from functools import lru_cache
from pathlib import Path

from .framework_spec import _digest, _file
from .schema import normalize_dtype
from .source_integrity import read_complete, source_tree
from .mesh import indexed_mesh_sites, infer_mesh, infer_wrapper_mesh
from .source_placement import placement_defaults, fsdp1_evidence, fsdp2_root_evidence, zero_bucket_evidence
from .model_config import config_path


_UNKNOWN = object()
_FIELDS = {
    "world_size", "fsdp_size", "fsdp_mesh_ndim", "tp_size", "pp_size", "cp_size", "cp_comm_type", "ep_size",
    "grad_accum_steps", "zero_grad_set_to_none", "reshard_after_forward", "sequence_parallel",
    "weight_dtype", "compute_dtype", "master_dtype", "moment_dtype", "grad_dtype",
    "main_grad_dtype", "gradient_as_bucket_view", "reduce_dtype", "cpu_offload_params", "cpu_offload_optimizer", "amsgrad",
    "async_reduce_scatter_overlap",
}
_OBSERVED_CONFIG_KEYS = ("fwd_prefetch", "bwd_prefetch", "micro_batches_fill_drain")
_ALIASES = {
    "gradient_accumulation_steps": "grad_accum_steps",
    "tensor_model_parallel_size": "tp_size", "pipeline_model_parallel_size": "pp_size",
    "context_parallel_size": "cp_size", "expert_model_parallel_size": "ep_size",
    "context_parallel_algo": "cp_comm_type",
}


def scalar(node, env):
    """Evaluate a small scalar language; unresolved is distinct from False, 0 and None."""
    if isinstance(node, (ast.Subscript, ast.Attribute)):
        path = config_path(node, include_root=True)
        if path is not None:
            return env.get(path, _UNKNOWN)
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
    if isinstance(node, ast.Call) and not node.keywords:
        if isinstance(node.func, ast.Name) and node.func.id == "getattr" and len(node.args) in (2, 3):
            obj, key = node.args[:2]
            root = config_path(obj, include_root=True)
            if root and isinstance(key, ast.Constant) and isinstance(key.value, str) and key.value.isidentifier():
                return env.get(root + "." + key.value, _UNKNOWN)
    if isinstance(node, ast.BoolOp):
        for part in node.values:
            value = scalar(part, env)
            if value is _UNKNOWN or bool(value) == isinstance(node.op, ast.Or):
                return value
        return value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        value = scalar(node.operand, env)
        return _UNKNOWN if value is _UNKNOWN else not value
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
            if isinstance(node.op, ast.Mod) and b:
                return a % b
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        a, b = scalar(node.left, env), scalar(node.comparators[0], env)
        if isinstance(node.ops[0], (ast.In, ast.NotIn)) and isinstance(b, list) and not b:
            return isinstance(node.ops[0], ast.NotIn)
        if a is not _UNKNOWN and b is not _UNKNOWN:
            if (isinstance(node.ops[0], (ast.Is, ast.IsNot))
                    and (a is None or b is None or type(b) is bool)):
                return (a is b) == isinstance(node.ops[0], ast.Is)
            if isinstance(node.ops[0], ast.Eq):
                return a == b
            if isinstance(node.ops[0], ast.NotEq):
                return a != b
            if type(a) is int and type(b) is int:
                if isinstance(node.ops[0], ast.Lt):
                    return a < b
                if isinstance(node.ops[0], ast.LtE):
                    return a <= b
                if isinstance(node.ops[0], ast.Gt):
                    return a > b
                if isinstance(node.ops[0], ast.GtE):
                    return a >= b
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
            if fn == "TransformerConfig":
                if any(k.arg == "cp_comm_type" and isinstance(k.value, (ast.List, ast.Tuple))
                       for k in node.keywords):
                    raise ValueError("Only one cp_comm_type shared by all layers is supported")
                for key in ("context_parallel_size", "cp_comm_type"):
                    if key in kwargs:
                        put(_ALIASES.get(key, key), kwargs[key], node.lineno)
            elif fn == "zero_grad":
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


def _batch_flags(cfg):
    args = cfg.get("args")
    if not isinstance(args, list):
        return {}
    target_flags = {
        "--global-batch-size": "global_batch_size",
        "--micro-batch-size": "micro_batch_size",
        "--tensor-model-parallel-size": "tp_size",
        "--pipeline-model-parallel-size": "pp_size",
        "--context-parallel-size": "cp_size",
    }
    parsed: dict[str, int] = {}
    for i, tok in enumerate(args):
        if not isinstance(tok, str):
            continue
        flag, sep, raw = tok.partition("=")
        if flag not in target_flags:
            continue
        if not sep:
            raw = args[i+1] if i+1 < len(args) else None
        if type(raw) not in (str, int) or not str(raw).isdecimal() or int(raw) <= 0:
            raise ValueError(f"Expected a positive integer for {flag}")
        if parsed.setdefault(target_flags[flag], int(raw)) != int(raw):
            raise ValueError(f"Conflicting values for {flag}")
    return parsed


def _cli_num_microbatches(cfg, parsed):
    if "global_batch_size" not in parsed:
        return None
    gbs = parsed["global_batch_size"]
    mbs = parsed.get("micro_batch_size", cfg.get("micro_batch_size"))
    world = cfg.get("world_size")
    tp = parsed.get("tp_size", cfg.get("tp_size", cfg.get("tensor_model_parallel_size", 1)))
    pp = parsed.get("pp_size", cfg.get("pp_size", cfg.get("pipeline_model_parallel_size", 1)))
    cp = parsed.get("cp_size", cfg.get("cp_size", cfg.get("context_parallel_size", 1)))
    vals = (gbs, mbs, world, tp, pp, cp)
    if any(type(v) is not int or v <= 0 for v in vals):
        return None
    mp = tp * pp * cp
    if world % mp != 0:
        return None
    dp = world // mp
    if dp <= 0 or gbs % (mbs * dp) != 0:
        return None
    return gbs // (mbs * dp), {"global_batch_size": gbs, "micro_batch_size": mbs, "dp_size": dp}


def _fill_drain_sources(name, tree, count):
    """Recognize a literal fill loop drained by backward before one optimizer step."""
    for fn in (n for n in tree.body if isinstance(n, ast.FunctionDef)):
        for update in (s for s in fn.body if isinstance(s, ast.For)):
            for i, fill in enumerate(update.body):
                if not (isinstance(fill, ast.For) and isinstance(fill.iter, ast.Call)
                        and ast.unparse(fill.iter.func) == "range" and len(fill.iter.args) == 1
                        and scalar(fill.iter.args[0], {}) == count):
                    continue
                if any(isinstance(n, (ast.Break, ast.Continue, ast.Return)) for n in ast.walk(fill)):
                    continue
                queues = [s.value.func.value.id for s in fill.body
                          if isinstance(s, ast.Expr) and isinstance(s.value, ast.Call)
                          and isinstance(s.value.func, ast.Attribute) and s.value.func.attr == "append"
                          and isinstance(s.value.func.value, ast.Name)]
                if len(queues) != 1:
                    continue
                queue = queues[0]
                if not any(isinstance(s, ast.Assign) and isinstance(s.value, ast.List) and not s.value.elts
                           and any(ast.unparse(t) == queue for t in s.targets) for s in update.body[:i]):
                    continue
                for j, drain in enumerate(update.body[i+1:], i+1):
                    if not isinstance(drain, ast.While) or ast.unparse(drain.test) != queue:
                        continue
                    calls = [ast.unparse(n.func) for n in ast.walk(drain) if isinstance(n, ast.Call)]
                    if calls.count(queue + ".pop") != 1 or not any(c.endswith(".backward") for c in calls):
                        continue
                    steps = [k for k, s in enumerate(update.body) for n in ast.walk(s)
                             if isinstance(n, ast.Call) and ast.unparse(n.func).endswith(".step")]
                    if len(steps) == 1 and steps[0] > j:
                        yield name, fn.name, fill.lineno


@lru_cache(maxsize=192)
def _source_index(data):
    """Cache syntactic candidates, never the value of a configuration-dependent guard."""
    imports, sites = [], []
    for node in ast.walk(source_tree(data)):
        if isinstance(node, (ast.ImportFrom, ast.Import)):
            imports.append(node)
        elif isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            sites.append((node, None))
        elif isinstance(node, ast.Call):
            fn = ast.unparse(node.func).split(".")[-1]
            if fn in ("fully_shard", "release", "all_gather", "reduce_scatter", "all_reduce",
                      "wait_event", "zero_grad", "add_sub_device_mesh", "finalize_backward",
                      "reshard", "fully_shard_parallel_modules"):
                sites.append((node, fn))
    return tuple(imports), tuple(sites)


def _local_imports(root, seeds, read, manifest, review, limit=128):
    """Follow local modules only, within the same hash and root boundary as explicit inputs."""
    queue = list(dict.fromkeys(n for n in seeds if n and n.endswith(".py")))
    seen = set(queue)
    added = []
    for name in queue:
        parent = Path(name).parent
        imports, _ = _source_index(read(name))
        for stmt in imports:
            if isinstance(stmt, ast.ImportFrom):
                if stmt.level > len(parent.parts):
                    continue
                base = Path(*parent.parts[:len(parent.parts) - stmt.level + 1]) if stmt.level else Path()
                module = (stmt.module or "").split(".")
                paths = [base.joinpath(*module, a.name) for a in stmt.names if a.name != "*"]
                if stmt.module:
                    paths.insert(0, base.joinpath(*module))
            elif isinstance(stmt, ast.Import):
                paths = [Path(*a.name.split(".")) for a in stmt.names]
            else:
                continue
            if not getattr(stmt, "level", 0) and parent.parts:
                # Vendored packages can be nested below a version directory.
                # Resolve absolute imports within the current package, never via sys.path.
                for path in list(paths):
                    if path.parts and path.parts[0] in parent.parts:
                        depth = parent.parts.index(path.parts[0])
                        paths.append(Path(*parent.parts[:depth]) / path)
                paths += [parent / path for path in paths]
            for path in paths:
                for candidate in (path.with_suffix(".py"), path / "__init__.py"):
                    rel = candidate.as_posix()
                    if rel in seen or (manifest is not None and rel not in manifest):
                        continue
                    if not (root / candidate).is_file():
                        continue
                    if len(added) >= limit:
                        review.append(f"Local import scan reached {limit} additional files at {name}")
                        return added
                    seen.add(rel)
                    queue.append(rel)
                    added.append(rel)
    return added


def extract_facts(root: Path, *, config=None, trainer=None, entry=None, sources=(), zero_grad_owner=None,
                  input_manifest=None, case_index=None, case_id=None, env_profiles=None) -> dict:
    request = dict(config=config, trainer=trainer, entry=entry, sources=list(sources), zero_grad_owner=zero_grad_owner)
    files, locked, review, derived = {}, {}, [], {}
    manifest = None
    if input_manifest:
        request["input_manifest"] = input_manifest
        raw = _file(root, input_manifest).read_bytes()
        files[input_manifest] = hashlib.sha256(raw).hexdigest()
        manifest = json.loads(raw)
        if not isinstance(manifest, dict):
            raise ValueError("Input manifest must map relative paths to SHA-256")
    defaults, selectors, sites, zero_defaults = {}, [], [], []

    def read(name):
        data = read_complete(_file(root, name))
        files[name] = hashlib.sha256(data).hexdigest()
        if manifest is not None and manifest.get(Path(name).as_posix()) != files[name]:
            raise ValueError(f"Missing or modified original input: {name}")
        return data

    def lock(key, value, source):
        if value is _UNKNOWN or value in (None, "auto"):
            review.append(f"{key}: not resolved at {source}")
            return
        if key.endswith("_dtype"):
            value = normalize_dtype(value)
        elif key == "cp_comm_type":
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Expected one cp_comm_type for all layers at {source}")
        elif key != "sharding_strategy":
            kind = int if key.endswith(("_size", "_steps", "_ndim")) else bool
            if type(value) is not kind:
                raise ValueError(f"{key}: expected {kind.__name__} at {source}")
        if key in locked and locked[key]["value"] != value:
            raise ValueError(f"Conflicting facts for {key}: {locked[key]} vs {source}={value}")
        locked.setdefault(key, {"value": value, "sources": []})["sources"].append(source)

    case = {}
    if case_index or case_id is not None:
        if not case_index or case_id is None:
            raise ValueError("Provide case_index and case_id together")
        cases = json.loads(read(case_index))
        matches = [c for c in cases if str(c["id"]) == str(case_id)]
        if len(matches) != 1:
            raise ValueError(f"Expected one case with id {case_id}")
        case = matches[0]
        request.update(case_index=case_index, case_id=case_id)
        if config and config != case["resolved_config_path"]:
            raise ValueError("Config conflicts with case index")
        config = request["config"] = case["resolved_config_path"]
        for field in ("framework_source_paths", "model_source_paths", "helper_modules", "backend_source_paths"):
            request["sources"].extend(case.get(field) or [])
        if trainer and case.get("train_script_path") and trainer != case["train_script_path"]:
            raise ValueError("Trainer conflicts with case index")
        trainer = trainer or case.get("train_script_path")
    cfg = json.loads(read(config)) if config else {}
    if not isinstance(cfg, dict):
        raise ValueError("Resolved training config must be a JSON object")
    if cfg.get("train_script_path") and trainer and trainer != cfg["train_script_path"]:
        raise ValueError("Trainer conflicts with resolved config")
    trainer = request["trainer"] = trainer or cfg.get("train_script_path")
    for field in ("framework_source_paths", "model_source_paths", "helper_modules", "backend_source_paths"):
        request["sources"].extend(cfg.get(field) or [])
    request["sources"] = list(dict.fromkeys(request["sources"]))
    environment = {}
    if not env_profiles and cfg.get("env_profile"):
        review.append(f"Unbound env_profile={cfg['env_profile']!r}. Supply --env-profiles to resolve "
                      "version-specific framework and device rules before accepting this estimate.")
    if env_profiles:
        request["env_profiles"] = env_profiles
        profiles = json.loads(read(env_profiles))
        if cfg.get("env_profile") not in profiles:
            raise ValueError("Unknown env_profile in resolved config")
        environment = profiles[cfg["env_profile"]]
    for field in ("hardware", "cann", "torch_npu", "dispatch", "arch"):
        if field in cfg and field in environment and cfg[field] != environment[field]:
            raise ValueError(f"Backend {field} conflicts with environment")
        value = cfg.get(field, environment.get(field))
        if value is not None:
            derived[f"backend:{field}"] = {"value": value, "source": config if field in cfg else env_profiles}
    # Compare global graph dimensions, never the per-rank shard sizes. Keep the
    # source of each value so a model default cannot mask a training override.
    model_path = cfg.get("model_config_path")
    model = json.loads(read(model_path)) if model_path else {}
    if not isinstance(model, dict):
        raise ValueError("Expected a model configuration object")
    for field, dim in (("seq_len", "S"), ("micro_batch_size", "B"),
                       ("vocab_size", "V"), ("hidden_size", "H")):
        src, values = (config, cfg) if field in cfg else (model_path, model)
        if type(values.get(field)) is int:
            derived[f"graph:{dim}"] = {"value": values[field], "source": f"{src}:{field}"}
    for field in ("gradient_checkpointing", "embedding_backward_accum_dtype"):
        if field in cfg:
            derived[f"graph:{field}"] = {"value": cfg[field], "source": f"{config}:{field}"}
    if "embedding_backward_accum_dtype" in cfg and cfg["embedding_backward_accum_dtype"] not in ("none", "fp32"):
        raise ValueError("Expected embedding_backward_accum_dtype fp32 or none")
    args = cfg.get("args")
    if isinstance(args, list) and all(isinstance(arg, str) for arg in args):
        for i, arg in enumerate(args):
            flag, sep, value = arg.partition("=")
            if flag == "--sequence-parallel":
                if sep:
                    raise ValueError("Expected a standalone --sequence-parallel flag")
                lock("sequence_parallel", True, f"{config}:args[{i}]")
                continue
            if flag not in ("--cp-comm-type", "--context-parallel-algo", "--context-parallel-size"):
                continue
            if not sep:
                if i + 1 >= len(args) or args[i+1].startswith("--"):
                    raise ValueError(f"Missing {flag} value")
                value = args[i+1]
                if flag == "--cp-comm-type" and i + 2 < len(args) and not args[i+2].startswith("--"):
                    raise ValueError("Only one cp_comm_type shared by all layers is supported")
            # Preserve vendor algorithm names. Unmodeled CP must never fall
            # back to the full K/V gather of an unspecified policy.
            if flag == "--context-parallel-size":
                lock("cp_size", int(value), f"{config}:args[{i}]")
            else:
                lock("cp_comm_type", value, f"{config}:args[{i}]")
    parsed = _batch_flags(cfg)
    for key in ("tp_size", "pp_size", "cp_size"):
        if key in parsed:
            if key in cfg and cfg[key] != parsed[key]:
                raise ValueError(f"Conflicting {key} in config and CLI")
            if key not in cfg and key not in locked:
                lock(key, parsed[key], f"{config}:args")
    for key in ("global_batch_size", "micro_batch_size"):
        value = cfg.get(key)
        if value is not None and (type(value) is not int or value <= 0):
            raise ValueError(f"Expected a positive integer for {key}")
        if key in parsed and value is not None and parsed[key] != value:
            raise ValueError(f"Conflicting {key} in config and CLI")
    cli_mb = _cli_num_microbatches(cfg, parsed)
    if not cli_mb and "micro_batch_size" in parsed:
        derived.setdefault("graph:B", dict(value=parsed["micro_batch_size"], source=f"{config}:args"))
    if cfg.get("global_batch_size") is not None or (not cli_mb and "global_batch_size" in parsed):
        derived["config:global_batch_size"] = dict(
            value=parsed.get("global_batch_size", cfg.get("global_batch_size")),
            source=f"{config}:global_batch_size" if "global_batch_size" in cfg else f"{config}:args")
    if cli_mb is not None:
        cli_num, meta = cli_mb
        derived["cli:num_microbatches"] = {
            "value": cli_num,
            "dp_size": meta["dp_size"],
            "micro_batch_size": meta["micro_batch_size"],
            "source": (
                f"{config}:args(global_batch_size={meta['global_batch_size']},"
                f"micro_batch_size={meta['micro_batch_size']},dp={meta['dp_size']})"
            ),
        }
    for key, value in cfg.items():
        if key in _OBSERVED_CONFIG_KEYS:
            if value is not None:
                derived[f"config:{key}"] = {"value": value, "source": f"{config}:{key}"}
            continue
        field = _ALIASES.get(key, key)
        if field == "grad_accum_steps" and cli_mb is not None and type(value) is int and value != cli_mb[0]:
            derived[f"config:{key}"] = {"value": value, "source": f"{config}:{key}"}
            review.append(
                f"grad_accum_steps: config has {value} while CLI args imply num_microbatches={cli_mb[0]} "
                f"(global_batch_size={cli_mb[1]['global_batch_size']}, "
                f"micro_batch_size={cli_mb[1]['micro_batch_size']}, dp={cli_mb[1]['dp_size']}); "
                f"verify active microbatch count from trainer source"
            )
            continue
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
    extra = _local_imports(root, [trainer, *request["sources"]], read, manifest, review)
    mesh_sites, pipeline_sites = [], []
    fill_count = cfg.get("micro_batches_fill_drain")
    pipeline = (type(fill_count) is int and fill_count > 1 and locked.get("pp_size", {}).get("value", 1) > 1
                and not cli_mb and cfg.get("grad_accum_steps", 1) == 1)
    for name in [*request["sources"], *extra]:
        data = read(name)
        if not name.endswith(".py"):
            continue  # Index backend implementations without interpreting them as Python.
        tree = source_tree(data)
        if b"get_hsdp_device_mesh" in data:
            mesh_sites.extend(indexed_mesh_sites(name, tree))
        if pipeline and b".backward(" in data:
            pipeline_sites.extend(_fill_drain_sources(name, tree, fill_count))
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
        for node, fn in _source_index(data)[1]:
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
            if fn != "fully_shard_parallel_modules":
                sites.append({"file": name, "line": node.lineno, "call": fn})
            if (fn == "fully_shard_parallel_modules" and any(
                    isinstance(a, ast.Call) and ast.unparse(a.func).endswith(".get_device_mesh")
                    and a.args and scalar(a.args[0], {}) == "dp_fsdp" for a in node.args)):
                sites.append({"file": name, "line": node.lineno, "call": fn + ".dp_fsdp"})
            if fn == "add_sub_device_mesh" and any(scalar(a, {}) == "dp_fsdp" for a in node.args):
                sites.append({"file": name, "line": node.lineno, "call": fn + ".dp_fsdp"})
                expr = next((a.value for a in node.keywords if a.arg == "flatten"), None)
                value = scalar(expr, env)
                if type(value) is bool and "dp_fsdp.flatten" not in derived:
                    derived["dp_fsdp.flatten"] = {"value": value, "source": f"{name}:{node.lineno}"}
                else:
                    review.append(f"{name}:{node.lineno}: resolve active dp_fsdp.flatten branch")
                review.append("Trace dp_fsdp mesh to active collective and check last reference to its output")
    if trainer:
        trainer_tree = source_tree(read(trainer))
        body = trainer_tree.body
        if entry:
            if "." in entry:
                cls_name, meth_name = entry.split(".", 1)
                classes = [n for n in body if isinstance(n, ast.ClassDef) and n.name == cls_name]
                if len(classes) != 1:
                    raise ValueError(f"Expected one top-level class {cls_name!r} in {trainer}")
                funcs = [
                    n for n in classes[0].body
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == meth_name
                ]
                if len(funcs) != 1:
                    raise ValueError(f"Expected one method {entry!r} in {trainer}")
                body = funcs[0].body
            else:
                funcs = [n for n in body if isinstance(n, ast.FunctionDef) and n.name == entry]
                if len(funcs) != 1:
                    raise ValueError(f"Expected one top-level function {entry!r} in {trainer}")
                body = funcs[0].body
        infer_mesh(trainer, body, sites, derived, review)
        infer_wrapper_mesh(trainer_tree, mesh_sites, derived)
        if "mode" in cfg and "mode" in case and cfg["mode"] != case["mode"]:
            raise ValueError("Trainer mode conflicts with case index")
        wrapper = fsdp1_evidence(trainer, trainer_tree, cfg.get("mode", case.get("mode")), files, read,
                                 environment.get("torch", cfg.get("torch_version")))
        if wrapper:
            derived["placement:fsdp1"] = wrapper
        owner = fsdp2_root_evidence(trainer, trainer_tree, cfg.get("mode", case.get("mode")), files, read)
        if owner:
            derived["placement:fsdp2_root"] = owner
        from .source_lifecycle import lifecycle_evidence
        lifecycle = lifecycle_evidence(root, trainer, trainer_tree, body, cfg, environment, files, read, manifest)
        if lifecycle:
            derived["execution:lifecycle"] = lifecycle
        if pipeline_sites:
            imports = {(n.module, a.name): a.asname or a.name for n in ast.walk(trainer_tree)
                       if isinstance(n, ast.ImportFrom) for a in n.names}
            called = {n.func.id for n in ast.walk(trainer_tree) if isinstance(n, ast.Call)
                      and isinstance(n.func, ast.Name)}
            matches = [(file, line) for file, func, line in pipeline_sites
                       if imports.get((Path(file).stem, func)) in called]
            if len(matches) == 1:
                file, line = matches[0]
                if "grad_accum_steps" in locked:
                    derived["config:grad_accum_steps"] = dict(value=locked.pop("grad_accum_steps")["value"],
                                                              source=f"{config}:grad_accum_steps")
                lock("grad_accum_steps", fill_count, f"{file}:{line} fill/drain loop before optimizer.step")
                review.append(f"Verify fill/drain branch at {file}:{line}: {fill_count} backwards per update")
        _trainer(body, dict(env), lambda k, v, line: lock(k, v, f"{trainer}:{line}"), review, zero_defaults)
    _zero_precision(cfg, defaults, selectors, lock, review, derived)
    bucket = zero_bucket_evidence(cfg, files, read, environment.get("deepspeed", cfg.get("deepspeed_version")))
    if bucket:
        derived["placement:zero_bucket"] = bucket
    if cli_mb and "grad_accum_steps" not in locked and not any(q.startswith("grad_accum_steps:") for q in review):
        review.append(f"grad_accum_steps: CLI args imply num_microbatches={cli_mb[0]}. "
                      "Verify the active batch and data parallel group against the trainer.")
    questions = {_digest([files, question]): question for question in review}
    return {"schema_version": "mempred-facts-v1", "request": request, "files": files, "questions": questions,
            "local_imports": extra,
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
        if len(ids) > 1:
            raise ValueError("Use question_reviews with individual source lines and reasons for multiple questions")
        for question in ids:
            if question not in remaining:
                raise ValueError("Duplicate question resolution")
            if remaining[question].startswith("line "):
                raise ValueError("Use question_reviews to cite the unresolved trainer line")
            remaining.pop(question)
        for question, claim in item.get("question_reviews", {}).items():
            if question not in remaining:
                raise ValueError("Duplicate or unknown question review")
            if report["files"].get(claim["file"]) != audit["source_hashes"][claim["file"]]:
                raise ValueError("Question review must cite an indexed fact source")
            text = remaining[question]
            if text.startswith("line ") and text.split(":")[0][5:].isdigit():
                line = int(text.split(":")[0][5:])
                start, end = claim["lines"]
                if claim["file"] != report["request"]["trainer"] or not start <= line <= end:
                    raise ValueError(f"Review must include trainer line {line}")
            remaining.pop(question)
    return list(remaining.values())


def check_model_config(notes, facts, root):
    """Check source-derived graphs against the original model file indexed by the trainer."""
    digests = [n.split("=", 1)[1] for n in notes if n.startswith("model_config_sha256=")]
    if not digests:
        return
    config = facts["request"].get("config")
    if config:
        model_path = json.loads(_file(root, config).read_bytes()).get("model_config_path")
        if model_path and digests != [facts["files"][model_path]]:
            raise ValueError(f"Graph model config conflicts with trainer model_config_path: {model_path}")
    return list(notes)


def audit_graph(graph, plan, facts, root):
    """Cross-check declared global dimensions and backend choices before simulation."""
    audit = {"graph_sha256": _digest(graph.to_dict()), "checked": {}, "unmatched": [], "backend": {}}
    source_notes = check_model_config(graph.manifest.notes, facts, root)
    if source_notes:
        audit["source_notes"] = source_notes
    for key, fact in facts["derived"].items():
        if not key.startswith("graph:"):
            continue
        field = key.split(":", 1)[1]
        if field == "embedding_backward_accum_dtype":
            continue
        if field == "gradient_checkpointing":
            actual = any(b.checkpoint for b in graph.blocks)
        elif field in graph.dims:
            actual = graph.dims[field]
        else:
            audit["unmatched"].append(field)
            continue
        if actual != fact["value"]:
            raise ValueError(f"Graph {field}={actual} conflicts with {fact['source']}={fact['value']}")
        audit["checked"][field] = fact

    if plan.inference_only or plan.compute_dtype not in ("bf16", "fp16"):
        return audit
    for block in graph.blocks:
        for node in block.ops:
            if node.op != "embedding":
                continue
            value = node.attrs.get("backward_accum_dtype")
            if value is None and "backward_accum_evidence" not in node.attrs:
                audit["backend"][node.id] = {"value": None, "resolution": "defer_to_backend"}
                continue
            if value not in ("fp32", "none"):
                raise ValueError(f"{node.id}: declare backward_accum_dtype explicitly (fp32 or none)")
            contract = facts["derived"].get("graph:embedding_backward_accum_dtype")
            if contract:
                audit["backend"][node.id] = contract
                continue
            if "backward_accum_evidence" not in node.attrs:
                audit["backend"][node.id] = {"value": value, "assumed": True}
                continue
            ref = node.attrs.get("backward_accum_evidence")
            if not isinstance(ref, dict) or ref.get("value") != value:
                raise ValueError(f"{node.id}: require backward_accum_evidence for {value}")
            path, lines = ref.get("file"), ref.get("lines")
            if path not in facts["request"]["sources"] or not isinstance(lines, list) or len(lines) != 2:
                raise ValueError(f"{node.id}: index backend source and cite [first, last] lines")
            content = _file(root, path).read_bytes().splitlines()
            if (not all(type(n) is int for n in lines) or not 1 <= lines[0] <= lines[1] <= len(content)
                    or not any(line.strip() for line in content[lines[0]-1:lines[1]])):
                raise ValueError(f"{node.id}: invalid backward_accum_evidence lines")
            audit["backend"][node.id] = ref
    return audit


def verify_facts(report: dict, root: Path) -> dict:
    fresh = extract_facts(root, **report["request"])
    if not fresh["files"] or json.dumps(fresh, sort_keys=True) != json.dumps(report, sort_keys=True):
        raise ValueError("Fact report or source changed; extract facts again")
    return fresh


def apply_facts(raw: dict, report: dict) -> dict:
    """Fill absent plan fields before dataclass defaults; never silently replace a conflict."""
    result = placement_defaults(dict(raw), report)
    for field, fact in report["locked"].items():
        if field in raw:
            value = normalize_dtype(raw[field]) if field.endswith("_dtype") else raw[field]
            if type(value) is not type(fact["value"]) or value != fact["value"]:
                raise ValueError(f"Locked fact conflict: {field}={value!r}, expected {fact}")
        result[field] = fact["value"]
    micro = report.get("derived", {}).get("cli:num_microbatches")
    if micro and "grad_accum_steps" not in result and not result.get("inference_only"):
        # A CLI-derived fallback is weaker than a verified fact or an explicit plan.
        parallel = [result.get(k, 1) for k in ("tp_size", "pp_size", "cp_size")]
        if (all(type(v) is int and v > 0 for v in parallel)
                and result.get("world_size") == micro["dp_size"] * parallel[0] * parallel[1] * parallel[2]
                and report["derived"].get("graph:B", {}).get("value", micro["micro_batch_size"]) == micro["micro_batch_size"]):
            result["grad_accum_steps"] = micro["value"]
    stage = result.get("sharding_strategy", "")
    profile = result.get("framework_profile", "")
    if profile.startswith("deepspeed_zero") and stage and profile != f"deepspeed_{stage}":
        raise ValueError(f"Conflicting ZeRO profile and strategy: {profile}, {stage}")
    return result
