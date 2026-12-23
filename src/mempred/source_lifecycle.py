"""Read supported registration paths without importing target Python or consulting the host environment."""
import ast
import hashlib
from functools import lru_cache
from pathlib import Path
from .source_integrity import source_tree


def _function(tree, name):
    rows = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    return rows[0] if len(rows) == 1 else None


def _calls(node, name):
    return [n for n in ast.walk(node) if isinstance(n, ast.Call) and ast.unparse(n.func) == name]


def _imported(tree, module, name):
    return any(isinstance(s, ast.ImportFrom) and s.module == module and
               any(a.name == name and not a.asname for a in s.names) for s in tree.body)


def _reference(path, node):
    return dict(file=path, function=getattr(node, "name", "<registration>"), line=node.lineno,
                sha256=hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest())


def _version_guard(node, version):
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
        values = [_version_guard(n, version) for n in node.values]
        return None if None in values else any(values)
    if (isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.In)
            and isinstance(node.left, ast.Constant) and isinstance(node.left.value, str)
            and ast.unparse(node.comparators[0]) == "torch.__version__" and version):
        return node.left.value in version
    return None


def _patched_methods(body, version):
    methods = {}
    for stmt in body:
        if isinstance(stmt, ast.If):
            decision = _version_guard(stmt.test, version)
            if decision is None:
                if any(isinstance(n, ast.Assign) and ast.unparse(n.targets[0]).startswith(
                        ("FSDPState.", "FSDPParamGroup.")) for n in ast.walk(stmt)):
                    return {}
                continue
            selected = _patched_methods(stmt.body if decision else stmt.orelse, version)
            if not selected:
                return {}
        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.value, ast.Name):
            target = ast.unparse(stmt.targets[0])
            if not target.startswith(("FSDPState.", "FSDPParamGroup.")):
                continue
            selected = {target: stmt.value.id}
        elif isinstance(stmt, (ast.Return, ast.Raise)):
            break
        else:
            continue
        for key, value in selected.items():
            if methods.setdefault(key, value) != value:
                raise ValueError(f"Conflicting method replacements for {key}")
    return methods


def _retained_input(reduce, callback):
    """Require the owner, wait, release and guarded final cleanup on the same reference."""
    return _retention_contract(ast.unparse(reduce), ast.unparse(callback))


@lru_cache(maxsize=32)
def _retention_contract(reduction_code, callback_code):
    # Cache only this pure two-function analysis. Activation, environment and
    # candidate options are deliberately resolved outside this cache.
    reduce, callback = ast.parse(reduction_code).body[0], ast.parse(callback_code).body[0]
    owner = "self.comm_ctx.reduce_scatter_state"
    writes = [n for n in ast.walk(reduce) if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == owner]
    saves = [n for n in writes if isinstance(n.value, ast.Call) and
             ast.unparse(n.value.func) == "ReduceScatterState" and n.value.args
             and ast.unparse(n.value.args[0]) == "reduce_scatter_input"]
    clears = [n for n in writes if ast.unparse(n.value) == "None"]
    if len(saves) != 1 or len(clears) != 1 or len(writes) != 2 or clears[0].lineno >= saves[0].lineno:
        return False
    waits = [n for n in ast.walk(reduce) if isinstance(n, ast.Call) and ast.unparse(n.func).endswith(".wait_event")
             and n.args and ast.unparse(n.args[0]) == owner + ".event"]
    if not any(n.lineno < clears[0].lineno for n in waits):
        return False
    root = "self._comm_ctx.reduce_scatter_state"
    drops = [n for n in ast.walk(callback) if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == root]
    if len(drops) != 1 or ast.unparse(drops[0].value) != "None":
        return False
    def guarded(branch):
        scope = [node for stmt in branch.body for node in ast.walk(stmt)]
        return drops[0] in scope and any(isinstance(n, ast.Call) and ast.unparse(n.func).endswith(".wait_event")
                                        and n.args and ast.unparse(n.args[0]) == root + ".event"
                                        and n.lineno < drops[0].lineno for n in scope)
    return any(isinstance(n, ast.If) and ast.unparse(n.test) == "self._state_ctx.is_last_backward"
               and guarded(n) for n in ast.walk(callback))


def _last_step(fn, helpers):
    """Follow an induction variable through a last-iteration test and a positional helper argument."""
    for loop in fn.body:
        if not (isinstance(loop, ast.For) and isinstance(loop.iter, ast.Call)
                and ast.unparse(loop.iter.func) == "range" and len(loop.iter.args) == 1):
            continue
        count = ast.unparse(loop.iter.args[0])
        if count.split(".")[-1] not in ("gradient_accumulation_steps", "grad_accum_steps", "num_microbatches"):
            continue
        condition = f"{ast.unparse(loop.target)} == {count} - 1"
        scopes = [(None, loop.body)]
        for stmt in loop.body:
            if isinstance(stmt, ast.If):
                guard = ast.unparse(stmt.test)
                if guard.split(" or ")[0] in ("ps.fully_shard_parallel_size > 1", "fsdp_size > 1"):
                    scopes.append((guard, stmt.body))
        for guard, body in scopes:
            bindings = {}
            for line in body:
                if isinstance(line, ast.Assign) and len(line.targets) == 1:
                    bindings[ast.unparse(line.targets[0])] = ast.unparse(line.value)
                if not isinstance(line, ast.Expr) or not isinstance(line.value, ast.Call):
                    continue
                call = line.value
                name = ast.unparse(call.func)
                if name in helpers and len(call.args) == 2:
                    arg = ast.unparse(call.args[1])
                elif name.endswith(".set_is_last_backward") and len(call.args) == 1:
                    arg = ast.unparse(call.args[0])
                else:
                    continue
                if bindings.get(arg, arg) == condition and any(
                        isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
                        and ast.unparse(n.value.func).endswith(".backward")
                        and n.lineno > line.lineno for n in loop.body):
                    return name, guard
    return None


def _direct_hooks(body, trainer, result):
    for stmt in body:
        if isinstance(stmt, (ast.Return, ast.Raise)):
            break
        if isinstance(stmt, ast.If) and isinstance(stmt.test, ast.Constant):
            _direct_hooks(stmt.body if stmt.test.value else stmt.orelse, trainer, result)
            continue
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                name = ast.unparse(target)
                if name.startswith(("FSDPState.", "FSDPParamGroup.")):
                    result["pending"].append(f"Review direct replacement of {name} at {trainer}:{stmt.lineno}")
                    result["evidence"].append(_reference(trainer, stmt))
        if isinstance(stmt, (ast.If, ast.For, ast.With, ast.Try, ast.While)):
            for call in ast.walk(stmt):
                if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                        and call.func.attr in ("set_modules_to_forward_prefetch", "set_modules_to_backward_prefetch")):
                    result["pending"].append(f"Conditional {call.func.attr} at {trainer}:{call.lineno}")
            continue
        if not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)):
            continue
        call = stmt.value
        if not isinstance(call.func, ast.Attribute):
            continue
        for phase in ("forward", "backward"):
            if call.func.attr != f"set_modules_to_{phase}_prefetch":
                continue
            if len(call.args) != 1 or not isinstance(call.args[0], (ast.List, ast.Tuple)):
                result["pending"].append(f"Dynamic {phase} prefetch list at {trainer}:{stmt.lineno}")
                continue
            paths = [ast.unparse(n) for n in (call.func.value, *call.args[0].elts)]
            if not all(all(part.isidentifier() for part in p.split(".")) for p in paths):
                result["pending"].append(f"Dynamic {phase} prefetch target at {trainer}:{stmt.lineno}")
                continue
            names = [p.removeprefix("self.").removeprefix("model.") for p in paths]
            result["registrations"].append([phase, names[0], names[1:]])
            result["evidence"].append(_reference(trainer, stmt))


def _package_rules(package, module, load, trainer_tree, cfg, env, result):
    """Follow the package initializer, backend guard and versioned FSDP method replacements."""
    def get(rel):
        return load((package / rel).as_posix())

    def record(rel, fn):
        result["evidence"].append(_reference((package / rel).as_posix(), fn))

    init = get("__init__.py")
    if not init or not _imported(init, "ops", "apply_ops_patch") or not any(
            isinstance(s, ast.Expr) and isinstance(s.value, ast.Call)
            and ast.unparse(s.value.func) == "apply_ops_patch" for s in init.body):
        return
    ops = get("ops/__init__.py")
    apply = _function(ops, "apply_ops_patch") if ops else None
    if not apply or not any(isinstance(s, ast.Expr) and isinstance(s.value, ast.Call)
                            and ast.unparse(s.value.func) == "apply_fully_shard_patch" for s in apply.body):
        return
    result["package"] = module
    record("__init__.py", _calls(init, "apply_ops_patch")[0])
    record("ops/__init__.py", apply)
    # Resolve only from the supplied workload. Never read the prediction host's env.
    config_env, profile_env = cfg.get("env_vars") or {}, env.get("env_vars") or {}
    if not isinstance(config_env, dict) or not isinstance(profile_env, dict):
        raise ValueError("Expected a mapping of framework environment variables")
    backend = config_env.get("MM_FSDP_BACKEND", profile_env.get("MM_FSDP_BACKEND"))
    if profile_env.get("MM_FSDP_BACKEND", backend) != backend:
        raise ValueError("Conflicting MM_FSDP_BACKEND in training config and environment")
    if cfg.get("torch_version") and env.get("torch") and cfg["torch_version"] != env["torch"]:
        raise ValueError("Conflicting PyTorch versions in training config and environment")
    guards = [s for s in apply.body if isinstance(s, ast.If) and
              ast.unparse(s.test) == "envs.get('MM_FSDP_BACKEND') == 'pytorch'" and
              any(isinstance(t, ast.Return) for t in s.body)]
    for stmt in apply.body:
        if (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
                and ast.unparse(stmt.value.func) == "apply_fully_shard_patch"):
            break
        if stmt not in guards and any(isinstance(n, (ast.Return, ast.Raise)) for n in ast.walk(stmt)):
            result["pending"].append("Unsupported early exit before patch activation. Check backend guard.")
            return
    if guards and backend is None:
        settings = get("envs/envs.py")
        registrations = _calls(settings, "_register") if settings else []
        for call in registrations:
            values = {k.arg: k.value.value for k in call.keywords if isinstance(k.value, ast.Constant)}
            if values.get("name") == "MM_FSDP_BACKEND":
                backend = values.get("default")
                record("envs/envs.py", call)
                result["assumptions"].append(f"MM_FSDP_BACKEND={backend} from package default. Check launcher environment.")
    result["backend"] = backend
    if guards and backend == "pytorch":
        return
    if guards and backend != "training":
        result["pending"].append("Cannot determine active MM_FSDP_BACKEND. Check launcher environment.")
        return
    if not isinstance(result["torch"], str):
        result["pending"].append("Missing PyTorch version for method replacement. Verify active patch.")
        return
    rel = "ops/fully_shard/fully_shard.py"
    tree = get(rel)
    patch = _function(tree, "apply_fully_shard_patch") if tree else None
    if not patch or not _imported(ops, "fully_shard.fully_shard", "apply_fully_shard_patch"):
        result["pending"].append("Cannot trace apply_fully_shard_patch to indexed implementation.")
        return
    record(rel, patch)
    methods = _patched_methods(patch.body, result["torch"])
    if not methods:
        result["pending"].append("Unsupported or ambiguous framework patch branch. Verify the PyTorch version.")
        return
    result["patches"] = methods
    functions = {k: _function(tree, name) for k, name in methods.items()}
    for fn in functions.values():
        if fn:
            record(rel, fn)
    reduce = functions.get("FSDPParamGroup.post_backward")
    callback = functions.get("FSDPState._root_post_backward_final_callback")
    if reduce and callback and _retained_input(reduce, callback):
        engine, helper = get("train/train_engine.py"), get("utils/utils.py")
        if (engine and helper and _imported(trainer_tree, module + ".train.train_engine", "TrainEngine")
                and _calls(trainer_tree, "TrainEngine") and _calls(trainer_tree, "self.trainer.train")):
            cls = next((n for n in engine.body if isinstance(n, ast.ClassDef) and n.name == "TrainEngine"), None)
            fn = _function(cls, "train_step") if cls else None
            sync = _function(helper, "configure_hsdp_gradient_sync")
            if (fn and sync and _imported(engine, module + ".utils.utils", sync.name) and
                    _calls(engine, "self.train_step") and len(sync.args.args) == 2 and any(
                        isinstance(s, ast.Expr) and ast.unparse(s.value) ==
                        f"{sync.args.args[0].arg}.set_is_last_backward({sync.args.args[1].arg})" for s in sync.body)):
                flag = _last_step(fn, {sync.name})
                if flag:
                    result["retain_reduce"] = True
                    result["guard"] = flag[1]
                    record("train/train_engine.py", fn)
                    record("utils/utils.py", sync)
    if not result.get("retain_reduce"):
        result["pending_reduce"] = True
        result["pending"].append("Cannot prove guarded ReduceScatterState cleanup and last-backward call chain.")

    wrapper = get("distributed/torch_parallelize.py")
    registration = get("distributed/fully_shard_parallel.py")
    patterns = cfg.get("fsdp_apply_modules")
    if not patterns:
        return
    register = _function(registration, "set_modules_to_prefetch") if registration else None
    cls = next((n for n in wrapper.body if isinstance(n, ast.ClassDef) and n.name == "ParallelApplier"), None) if wrapper else None
    invoke = _function(cls, "__call__") if cls else None
    setter = _function(cls, "set_modules_to_prefetch") if cls else None
    forward = functions.get("FSDPState._pre_forward")
    post = functions.get("FSDPState._post_forward")
    wrap = _function(registration, "fully_shard_parallel_modules") if registration else None
    if (register and invoke and setter and forward and _calls(forward, "FSDPParamGroup._prefetch_unshard")
            and _imported(wrapper, "fully_shard_parallel", "set_modules_to_prefetch")
            and _imported(trainer_tree, module + ".distributed.torch_parallelize", "ParallelApplier")
            and _calls(trainer_tree, "ParallelApplier") and _calls(trainer_tree, "self.model_parallel_applier")
            and _calls(invoke, "self.set_modules_to_prefetch") and _calls(setter, "set_modules_to_prefetch")
            and _calls(register, "layer_modules[0].set_modules_to_forward_prefetch")
            and _calls(register, "layer_modules[-1].set_modules_to_backward_prefetch")
            and isinstance(patterns, list) and all(isinstance(p, str) and p for p in patterns)):
        result["patterns"] = patterns
        if (post and wrap and _calls(post, "self._fsdp_param_group.post_forward")
                and _calls(post, "self._register_pre_backward_hook")
                and any(call.args and ast.unparse(call.args[0]) == "model" for call in _calls(wrap, "shard_module"))):
            result["root_wrap"] = True
            record("distributed/fully_shard_parallel.py", wrap)
        record("distributed/torch_parallelize.py", invoke)
        record("distributed/torch_parallelize.py", setter)
        record("distributed/fully_shard_parallel.py", register)
        result["assumptions"].append("Assume the default module-order registrar runs without a model-specific override.")
    else:
        result["pending"].append("Cannot establish module prefetch registration order from the active wrapper.")


def _native_rules(body, trainer, files, load, result):
    """A literal training loop can also opt into delayed cleanup on unpatched FSDP."""
    entry = ast.Module(body=body, type_ignores=[])
    calls = [n for n in ast.walk(entry) if isinstance(n, ast.Call)
             and ast.unparse(n.func).endswith(".set_is_last_backward")]
    if not calls:
        return
    if len(calls) != 1 or not _last_step(entry, set()):
        result["pending"].append("Cannot resolve active set_is_last_backward flag from the training loop.")
        return
    methods = []
    for file, owner, name in (("_fsdp_param_group.py", "FSDPParamGroup", "post_backward"),
                              ("_fsdp_state.py", "FSDPState", "_root_post_backward_final_callback")):
        paths = [p for p in files if Path(p).name == file]
        if len(paths) != 1:
            break
        tree = load(paths[0])
        classes = [c for c in tree.body if isinstance(c, ast.ClassDef) and c.name == owner]
        method = _function(classes[0], name) if len(classes) == 1 else None
        if not method:
            break
        methods.append((paths[0], method))
    if (len(methods) == 2 and Path(methods[0][0]).parent == Path(methods[1][0]).parent
            and _retained_input(methods[0][1], methods[1][1])):
        result["retain_reduce"] = True
        result["evidence"].extend(_reference(path, method) for path, method in methods)
        result["evidence"].append(_reference(trainer, calls[0]))
    else:
        result["pending_reduce"] = True
        result["pending"].append("Check indexed FSDP wait and callback methods before retaining ReduceScatterState.")


def lifecycle_evidence(root, trainer, tree, body, cfg, environment, files, read, manifest):
    result = dict(torch=environment.get("torch") or cfg.get("torch_version"), registrations=[],
                  evidence=[], pending=[], assumptions=[])
    _direct_hooks(body, trainer, result)
    imports = {n.module.split(".")[0] for n in tree.body if isinstance(n, ast.ImportFrom) and n.module}
    # Only follow package initializers on this entry's import path. Additional
    # dependencies go through the same root, hash and manifest checks as facts.
    def load(name):
        if name not in files and (manifest is not None and name not in manifest or not (root / name).is_file()):
            return None
        return source_tree(read(name))

    for parent in Path(trainer).parents:
        if parent.name in imports and (parent / "__init__.py").as_posix() in files:
            _package_rules(parent, parent.name, load, tree, cfg, environment, result)
            break
    if not result.get("package") or result.get("backend") == "pytorch":
        _native_rules(body, trainer, files, load, result)
    if any("direct replacement" in message for message in result["pending"]):
        for field in ("patches", "retain_reduce", "patterns", "root_wrap"):
            result.pop(field, None)
    if result["evidence"] or result["pending"]:
        return dict(value=result, source=trainer)
