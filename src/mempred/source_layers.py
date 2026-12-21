"""Shared constructor checks for graph lowering and source review."""
import ast
from collections import defaultdict

from .facts import _UNKNOWN, scalar
from .config_source import defaults
from .model_config import config_path, mutates_config


def imported_names(tree):
    imports = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                root = alias.name.split(".")[0]
                imports[alias.asname or root] = alias.name if alias.asname else root
        elif isinstance(stmt, ast.ImportFrom) and not stmt.level:
            for alias in stmt.names:
                imports[alias.asname or alias.name] = f"{stmt.module}.{alias.name}"
    return imports


def qualified(node, imports):
    parts = ast.unparse(node).split(".")
    return ".".join([imports.get(parts[0], parts[0]), *parts[1:]])


def layer_shape(call, kind, env, *, inspect_only=False):
    """Return weight/bias shapes or leave the entire declaration unresolved."""
    if kind not in ("torch.nn.Linear", "torch.nn.Embedding"):
        return None
    linear = kind == "torch.nn.Linear"
    fields = ("in_features", "out_features", "bias") if linear else ("num_embeddings", "embedding_dim")
    if inspect_only and not linear:
        fields += ("padding_idx",)
    if len(call.args) > len(fields):
        return None
    opts = {k: scalar(v, env) for k, v in zip(fields, call.args)}
    for kw in call.keywords:
        if inspect_only and kw.arg in ("device", "dtype"):
            continue
        if kw.arg not in fields or kw.arg in opts:
            return None
        opts[kw.arg] = scalar(kw.value, env)
    a, b = (opts.get(k) for k in fields[:2])
    if type(a) is not int or type(b) is not int or min(a, b) <= 0 or (not inspect_only and type(opts.get("bias", True)) is not bool):
        return None
    return (b, a) if linear else (a, b), (b,) if linear and opts.get("bias", True) is True else None


def _parameter_shape(call, imports, env):
    tensor = call.args[0] if call.args else next((k.value for k in call.keywords if k.arg == "data"), None)
    if not isinstance(tensor, ast.Call) or qualified(tensor.func, imports) not in (
            "torch.ones", "torch.zeros", "torch.empty", "torch.randn", "torch.rand", "torch.full"):
        return None
    args = tensor.args or [kw.value for kw in tensor.keywords if kw.arg == "size"]
    if args and isinstance(args[0], (ast.List, ast.Tuple)):
        args = args[0].elts
    elif qualified(tensor.func, imports) == "torch.full":
        return None
    shape = tuple(scalar(x, env) for x in args)
    return shape if shape and all(type(d) is int and d > 0 for d in shape) else None


def _bind(fn, call, caller):
    params = fn.args.posonlyargs + fn.args.args
    values = {k: scalar(v, {}) for k, v in defaults(fn).items()}
    if call:
        if any(k.arg is None for k in call.keywords) or any(isinstance(v, ast.Starred) for v in call.args):
            return {}
        for param, value in zip(params[1:], call.args):
            values[param.arg] = scalar(value, caller)
        for kw in call.keywords:
            values[kw.arg] = scalar(kw.value, caller)
    return values


def config_scope(cls, fn, fields, section):
    """Exclude other modalities before their constructors can bind text dimensions."""
    labels = [cls.name] + [ast.unparse(a.annotation) for a in fn.args.args + fn.args.kwonlyargs
                           if a.annotation and a.arg in ("config", "cfg")]
    tag = str(fields.get("model_type", "")) + "." + (section or "")
    vision = any("vision" in n.lower() or "visual" in n.lower() for n in labels)
    if "vision" in tag.lower():
        return not vision and any("text" in n.lower() for n in labels)
    return vision and bool(section or fields.get("model_type") or "vision_config.hidden_size" in fields)


def _merge(left, right):
    return {key: val for key, val in left.items()
            if type(val) is type(right.get(key, _UNKNOWN)) and val == right.get(key, _UNKNOWN)}


def _factory_shape(call, env):
    # Megatron linear factories take an optional expert count followed by in/out widths.
    # Return the logical matrix only. A spec, TP and EP decide physical placement.
    if not call.args:
        return None
    slot = ast.unparse(call.args[0]).split(".")[-1].lower()
    if "linear" not in slot:
        return None
    dims = call.args[1:]
    if len(dims) in (2, 3):
        a, b = (scalar(v, env) for v in dims[-2:])
    else:
        opts = {kw.arg: scalar(kw.value, env) for kw in call.keywords}
        a, b = opts.get("input_size"), opts.get("output_size")
    return (b, a) if type(a) is int and type(b) is int and min(a, b) > 0 else None


def assigned_scalar(expr, env, fields, trace, review):
    """Only use a getattr fallback when a matching configuration source is available."""
    value = scalar(expr, env)
    if (value is _UNKNOWN and trace and isinstance(expr, ast.Call)
            and ast.unparse(expr.func) == "getattr" and len(expr.args) == 3 and not expr.keywords
            and config_path(expr.args[0]) == "" and isinstance(expr.args[1], ast.Constant)):
        field = expr.args[1].value
        if isinstance(field, str) and field not in trace["declared"] and field not in fields:
            value = scalar(expr.args[2], env)
            if value is not _UNKNOWN and review is not None:
                review.append(dict(reason="getattr_fallback", line=expr.lineno,
                                   field=field, value=value, expression=ast.unparse(expr)))
    return value


def constructor_candidates(tree, fields, bindings, section=None):
    """Interpret constructor bodies at local call sites. Do not infer instance counts."""
    imports = imported_names(tree)
    classes = {c.name: (c, fn) for c in tree.body if isinstance(c, ast.ClassDef)
               for fn in c.body if isinstance(fn, ast.FunctionDef) and fn.name == "__init__"}
    foreign = {name for name, (c, fn) in classes.items() if config_scope(c, fn, fields, section)}
    calls = defaultdict(list)
    for name, (_, fn) in classes.items():
        for node in ast.walk(fn):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in classes:
                calls[node.func.id].append((name, node))
    # Propagate an excluded caller to helpers used only by that modality.
    while True:
        extra = {k for k, users in calls.items() if all(owner in foreign for owner, _ in users)}
        if extra <= foreign:
            break
        foreign.update(extra)
    results = defaultdict(list)
    contexts = defaultdict(list)
    config_trace = bindings.get("configuration_source")
    audit = bindings["review"]
    is_mcore = any(x == "megatron.core.transformer.spec_utils.build_module" for x in imports.values())
    if is_mcore:
        fields = dict(fields)
        inferred = {}
        if type(fields.get("swiglu")) is bool and fields["swiglu"]:
            inferred["gated_linear_unit"] = True
        h, n = fields.get("hidden_size"), fields.get("num_attention_heads")
        if type(h) is int and type(n) is int and n > 0 and h % n == 0:
            inferred["kv_channels"] = h // n
            if not fields.get("group_query_attention"):
                inferred["num_query_groups"] = n
        for k, v in inferred.items():
            if k not in fields:
                fields[k] = v
                audit.append(dict(line=1, reason="assumed_factory_config", field=k, value=v))

    def walk(body, env, owner, caller, state="candidate", guards=(), *, emit=True):
        def guarded(path, node, flag, take):
            return (*path, dict(line=node.lineno, test=ast.unparse(node)[:160],
                                value=flag if type(flag) is bool else None, branch=take))

        def visit(expr, target, status, path):
            if isinstance(expr, ast.IfExp):
                flag = scalar(expr.test, env)
                for branch, take in ((expr.body, True), (expr.orelse, False)):
                    visit(branch, target, branch_state(status, flag, take), guarded(path, expr.test, flag, take))
                return
            if not isinstance(expr, ast.Call):
                return
            kind = qualified(expr.func, imports)
            if kind in classes and emit and owner not in foreign:
                callee = classes[kind][1]
                args = (callee.args.posonlyargs + callee.args.args)[1:]
                actual = {a.arg: v for a, v in zip(args, expr.args)}
                actual.update({kw.arg: kw.value for kw in expr.keywords})
                for arg in ("config", "cfg"):
                    if arg not in actual:
                        continue
                    source = config_path(actual[arg], include_root=True)
                    if source and source.endswith(".vision_config") and section != "vision_config":
                        status = "different_config"
                    elif not source or not any(k.startswith(source + ".") for k in env):
                        status = "unbound_config" if status != "inactive" else status
                entry = (expr, _bind(callee, expr, env), status, path)
                if len(contexts[kind]) >= 128:
                    raise ValueError(f"{kind}: too many constructor paths to resolve safely")
                contexts[kind].append(entry)
            if not emit:
                return
            shape = bias = None
            uncertain = False
            if kind in ("torch.nn.Linear", "torch.nn.Embedding"):
                dims = layer_shape(expr, kind, env, inspect_only=True)
                if dims:
                    shape, bias = dims
                if kind.endswith("Linear"):
                    b = expr.args[2] if len(expr.args) >= 3 else next(
                        (kw.value for kw in expr.keywords if kw.arg == "bias"), None)
                    uncertain = b is not None and type(scalar(b, env)) is not bool
                group = "layer_candidates"
            elif kind in ("torch.nn.Parameter", "torch.nn.parameter.Parameter"):
                group = "parameter_candidates"
                shape = _parameter_shape(expr, imports, env)
            elif kind.split(".")[-1] == "build_module":
                group = "factory_candidates"
                if kind == "megatron.core.transformer.spec_utils.build_module":
                    shape = _factory_shape(expr, env)
            else:
                return
            if owner in foreign:
                status = "different_config"
            if status in ("inactive", "different_config", "unbound_config"):
                shape = bias = None
            row = dict(scope=owner, line=expr.lineno, target=target, kind=kind,
                       expression=ast.unparse(expr), weight_shape=shape, bias_shape=bias,
                       bias_unknown=uncertain, status=status, caller_line=caller, guards=path)
            alloc = expr
            if group == "parameter_candidates":
                alloc = expr.args[0] if expr.args else next((k.value for k in expr.keywords if k.arg == "data"), None)
            if isinstance(alloc, ast.Call):
                for kw in alloc.keywords:
                    if kw.arg == "dtype" and not (isinstance(kw.value, ast.Constant) and kw.value.value is None):
                        row["declared_dtype"] = qualified(kw.value, imports)
            results[group, expr].append(row)

        for stmt in body:
            if isinstance(stmt, ast.If):
                test = scalar(stmt.test, env)
                left = walk(stmt.body, env.copy(), owner, caller, branch_state(state, test, True),
                            guarded(guards, stmt.test, test, True), emit=emit)
                right = walk(stmt.orelse, env.copy(), owner, caller, branch_state(state, test, False),
                             guarded(guards, stmt.test, test, False), emit=emit)
                env = left if test is True else right if test is False else _merge(left, right)
                continue
            if any(isinstance(n, ast.Call) and mutates_config(n) for n in ast.walk(stmt)):
                env.clear()
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                target, expr = stmt.targets[0], stmt.value
            elif isinstance(stmt, ast.AnnAssign) and stmt.value:
                target, expr = stmt.target, stmt.value
            elif isinstance(stmt, ast.AugAssign):
                target = stmt.target
                expr = ast.BinOp(left=target, op=stmt.op, right=stmt.value)
            else:
                for n in ast.walk(stmt):
                    if isinstance(getattr(n, "ctx", None), (ast.Store, ast.Del)):
                        if config_path(n) is not None:
                            env.clear()
                        env.pop(ast.unparse(n), None)
                continue
            key = ast.unparse(target)
            if key in ("self.config", "self.cfg") and isinstance(expr, ast.Name) and expr.id in ("config", "cfg"):
                env.update({key + k[len(expr.id):]: v for k, v in env.items() if k.startswith(expr.id + ".")})
                continue
            if config_path(target) is not None:
                env.clear()
                continue
            visit(expr, key, state, guards)
            value = assigned_scalar(expr, env, fields, config_trace, audit if emit else None)
            env[key] = value
        return env

    def branch_state(state, test, take):
        if state in ("inactive", "different_config", "unbound_config"):
            return state
        if type(test) is not bool:
            return "conditional"
        return state if test == take else "inactive"

    pending = set(classes)
    for _ in range(len(classes)):
        if not pending:
            break
        ready = [k for k in classes if k in pending and not any(o in pending for o, _ in calls[k])]
        for name in ready or sorted(pending):
            cls, fn = classes[name]
            roots = [a.arg for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs
                     if a.arg in ("config", "cfg")]
            base = {f"{roots[0]}.{k}": v for k, v in fields.items()} if len(roots) == 1 else {}
            if is_mcore:
                base.update({"self.config." + k: v for k, v in fields.items()})
                for parent in cls.bases:
                    if ast.unparse(parent) in classes:
                        parent_fn = classes[ast.unparse(parent)][1]
                        base = walk(parent_fn.body, base, name, None, emit=False)
            for call, params, status, path in list(contexts[name]) or [(None, _bind(fn, None, {}), "candidate", ())]:
                walk(fn.body, {**base, **params}, name, call.lineno if call else None, status, path)
            pending.remove(name)

    for group in ("layer_candidates", "parameter_candidates", "factory_candidates"):
        bindings[group] = []
    for (group, expr), variants in sorted(results.items(), key=lambda x: x[0][1].lineno):
        active = [v for v in variants if v["status"] not in ("inactive", "different_config")]
        row = dict((active or variants)[0])
        if len(variants) > 1:
            row["guards"] = ()
            if len({v["bias_shape"] for v in active}) > 1 or any(v["bias_unknown"] for v in active):
                row.update(bias_unknown=True, bias_shape=None)
            row["variants"] = variants
            row["caller_line"] = None
            if len({v["weight_shape"] for v in active}) > 1:
                row.update(weight_shape=None, bias_shape=None, status="multiple_shapes")
            elif active and (len(active) != len(variants) or any(v["status"] == "conditional" for v in active)):
                row["status"] = "conditional"
        bindings[group].append(row)
        if not active:
            continue
        if group == "factory_candidates":
            audit.append(dict(reason="verify_factory_dispatch_and_partition", **row))
        elif row["status"] == "multiple_shapes":
            audit.append(dict(reason="review_call_variants", **row))
        elif row["weight_shape"] is None:
            audit.append(dict(reason="unresolved_layer_shape" if group == "layer_candidates"
                              else "unresolved_parameter_shape", **row))
        if row["bias_unknown"]:
            audit.append(dict(reason="unresolved_bias", **row))
        if row["status"] == "conditional":
            audit.append(dict(reason="verify_branch", **row))
