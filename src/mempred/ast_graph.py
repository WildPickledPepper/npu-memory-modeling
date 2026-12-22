"""Conservative lowering of a small, statically resolvable torch.nn source subset."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from .source_integrity import read_complete

from .facts import scalar
from .model_config import read_model_config, scalar_fields
from .config_source import defaults, resolve_config
from .source_layers import _parameter_shape, assigned_scalar, config_scope, imported_names, layer_shape, qualified
from .ir import ModelGraphBuilder, ModelGraphSpec
from .schema import normalize_dtype


def symbolic_graph_from_source(path, signature, *, model_config=None, config_section=None,
                               config_source=None, trainer=None, base_model_config=None, module_sources=()):
    if not isinstance(signature, dict):
        raise ValueError("Expected an input signature object")
    if signature.get("architecture") == "decoder":
        from .decoder_graph import decoder_graph
        return decoder_graph(path, signature, model_config=model_config, config_section=config_section,
                             config_source=config_source, trainer=trainer, base_model_config=base_model_config,
                             module_sources=module_sources)
    if trainer or base_model_config or module_sources or "architecture" in signature:
        raise ValueError("Extended source bindings require architecture=decoder")
    return _module_graph(path, signature, model_config=model_config, config_section=config_section,
                         config_source=config_source).to_dict()


def graph_from_source(path: Path, signature: dict, **options) -> ModelGraphSpec:
    return ModelGraphSpec.from_dict(symbolic_graph_from_source(path, signature, **options))


def _module_graph(path, signature, *, model_config=None, config_section=None, config_source=None):
    """Build an executable graph or stop at the first unsupported expression."""
    content = read_complete(path)
    tree = ast.parse(content)
    if not isinstance(signature, dict):
        raise ValueError("Expected an input signature object")
    name = signature.get("class_name")
    if name is None:
        candidates = [n.name for n in tree.body if isinstance(n, ast.ClassDef)
                      and {"__init__", "forward"} <= {m.name for m in n.body if isinstance(m, ast.FunctionDef)}]
        if len(candidates) != 1:
            raise ValueError(f"Specify class_name in signature. Candidates: {candidates}")
        name = candidates[0]
    if model_config is not None:
        config, digest = read_model_config(model_config, config_section)
        if "config" in signature and json.dumps(signature["config"], sort_keys=True) != json.dumps(config, sort_keys=True):
            raise ValueError("Signature config conflicts with --model-config. Remove the copied config.")
    else:
        if config_section is not None or config_source:
            raise ValueError("config_section requires a model config")
        config = signature.get("config", {})
        if not isinstance(config, dict):
            raise ValueError("Expected a model configuration object")
    dtype = normalize_dtype(signature["weight_dtype"])
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name]
    if len(classes) != 1 or classes[0].decorator_list:
        raise ValueError(f"Expected one undecorated model class {name}")
    definitions = [n for n in classes[0].body if isinstance(n, ast.FunctionDef)]
    methods = {n.name: n for n in definitions}
    if len(definitions) != len(methods) or not {"__init__", "forward"} <= methods.keys():
        raise ValueError(f"{name}: expected unique __init__ and forward methods")
    init, forward = methods["__init__"], methods["forward"]
    builder = ModelGraphBuilder(name)
    builder.add_source_file(path.name)
    builder.add_note("source_sha256=" + hashlib.sha256(content).hexdigest())
    builder.add_note("signature_sha256=" + hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest())
    if model_config is not None:
        builder.add_source_file(model_config.name)
        builder.add_note("model_config_sha256=" + digest)
        builder.add_note("model_config_section=" + (config_section or "<root>"))
    group = signature.get("wrap_unit", name)
    config_args = {a.arg for a in init.args.posonlyargs + init.args.args + init.args.kwonlyargs
                   if a.arg in ("cfg", "config")}
    if len(config_args) > 1:
        raise ValueError(f"{name}: ambiguous model config arguments")
    fields, trace = resolve_config(tree, path, config, config_source) if model_config else (dict(scalar_fields(config)), None)
    if config_scope(classes[0], init, fields, config_section):
        raise ValueError(f"{name}: incompatible model configuration section")
    if trace:
        builder.add_source_file(trace["file"])
        builder.add_note("configuration_source_sha256=" + trace["sha256"])
        for change in trace["changes"]:
            builder.add_note(f"{trace['file']}:{change['line']} {change['field']}={change['value']!r}")
    fields.update({k: v for k, v in config.items() if type(v) is float})
    env = {f"{prefix}.{key}": v for key, v in fields.items() for prefix in config_args}
    local_classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    constructing, scopes, weights, prefix = [], {}, {}, ""
    modules, tensors, stacks, imports = {}, {}, {}, imported_names(tree)

    def unsupported(node):
        raise ValueError(f"{path.name}:{node.lineno}: needs review: {ast.unparse(node)[:120]}")

    def value_of(node):
        if isinstance(node, ast.Constant) and type(node.value) is float:
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            val = value_of(node.operand)
            if type(val) in (int, float):
                return -val
        return scalar(node, env)

    def bind(fn, call):
        params = [p.arg for p in fn.args.posonlyargs + fn.args.args][1:]
        allowed = set(params + [p.arg for p in fn.args.kwonlyargs])
        if fn.args.vararg or fn.args.kwarg or len(call.args) > len(params):
            unsupported(call)
        values = dict(zip(params, call.args))
        for kw in call.keywords:
            if kw.arg not in allowed or kw.arg in values:
                unsupported(call)
            values[kw.arg] = kw.value
        values = {**defaults(fn), **values}
        if set(values) != allowed:
            unsupported(call)
        return values

    def declare(attr, call):
        if not isinstance(call, ast.Call) or attr in modules:
            unsupported(call)
        kind = qualified(call.func, imports)
        if kind in local_classes:
            cls = local_classes[kind]
            funcs = [f for f in cls.body if isinstance(f, ast.FunctionDef)]
            table = {f.name: f for f in funcs}
            if (cls.decorator_list or len(table) != len(funcs) or not {"__init__", "forward"} <= table.keys()
                    or table["__init__"] in constructing or len(constructing) >= 16
                    or sum(isinstance(c, ast.ClassDef) and c.name == kind for c in tree.body) != 1):
                unsupported(call)
            args = bind(table["__init__"], call)
            nested = {}
            for key, arg in args.items():
                arg_name = ast.unparse(arg)
                if arg_name in ("cfg", "config", "self.cfg", "self.config"):
                    nested.update({key + k[len(arg_name):]: v for k, v in env.items()
                                   if k.startswith(arg_name + ".")})
                else:
                    nested[key] = value_of(arg)
            construct(attr + ".", table, nested)
            modules[attr] = ("local", None, None)
            return
        if kind == "torch.nn.Dropout":
            opts = options(call, ("p", "inplace"))
            if opts.get("inplace", False) is not False:
                unsupported(call)
            modules[attr] = ("dropout", probability(call, opts.get("p", 0.5)), None)
            return
        if kind == "torch.nn.RMSNorm":
            opts = options(call, ("normalized_shape", "eps", "elementwise_affine"))
            width = opts.get("normalized_shape")
            if type(width) is not int or width < 1 or opts.get("elementwise_affine", True) is not True:
                unsupported(call)
            weight = builder.add_param(attr + ".weight", group, (width,), dtype=dtype)
            modules[attr] = ("rmsnorm", weight, None)
            builder.add_unknown(f"{attr}: nn.RMSNorm uses an assumed FP32 reduction. Check native implementation.")
            return
        if kind == "torch.nn.Parameter" and len(call.args) == 1 and not call.keywords:
            factory = call.args[0]
            if isinstance(factory, ast.Call) and not factory.keywords:
                shape = _parameter_shape(call, imports, env)
                if shape and len(shape) == 1 and qualified(factory.func, imports) != "torch.full":
                    weights[attr] = builder.add_param(attr, group, shape, dtype=dtype)
                    return
        shape = layer_shape(call, kind, env)
        if shape is None:
            unsupported(call)
        linear = kind == "torch.nn.Linear"
        weight = builder.add_param(attr + ".weight", group, shape[0],
                                   dtype=dtype, role="fc" if linear else "embed")
        bias = builder.add_param(attr + ".bias", group, shape[1], dtype=dtype) if shape[1] else None
        modules[attr] = ("linear" if linear else "embedding", weight, bias)

    def options(call, keys, skip=0):
        if len(call.args) - skip > len(keys):
            unsupported(call)
        opts = dict(zip(keys, call.args[skip:]))
        for kw in call.keywords:
            if kw.arg not in keys or kw.arg in opts:
                unsupported(call)
            opts[kw.arg] = kw.value
        return {key: value_of(arg) for key, arg in opts.items()}

    def probability(call, value):
        if type(value) not in (float, int) or not 0 <= value <= 1:
            unsupported(call)
        return value

    def statements(fn):
        if fn.decorator_list:
            unsupported(fn)
        return [s for s in fn.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant)
                                           and isinstance(s.value.value, str))]

    def selected(body):
        for stmt in body:
            if isinstance(stmt, ast.If):
                test = scalar(stmt.test, env)
                if type(test) is not bool:
                    unsupported(stmt.test)
                builder.add_note(f"{path.name}:{stmt.lineno} {ast.unparse(stmt.test)} -> {test}")
                yield from selected(stmt.body if test else stmt.orelse)
            else:
                yield stmt

    def construct(scope, table, bindings):
        nonlocal prefix, env, config_args
        prev = prefix, env, config_args
        prefix, env = scope, bindings
        signature_args = table["__init__"].args
        config_args = {a.arg for a in (*signature_args.posonlyargs, *signature_args.args, *signature_args.kwonlyargs)
                       if a.arg in ("cfg", "config")}
        constructing.append(table["__init__"])
        for stmt in selected(statements(table["__init__"])):
            if isinstance(stmt, ast.Expr) and ast.unparse(stmt.value) == "super().__init__()":
                continue
            if isinstance(stmt, ast.AnnAssign) and stmt.value:
                stmt = ast.copy_location(ast.Assign(targets=[stmt.target], value=stmt.value), stmt)
            if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
                unsupported(stmt)
            target, value = ast.unparse(stmt.targets[0]), stmt.value
            if target in ("self.config", "self.cfg") and ast.unparse(value) in config_args:
                source = ast.unparse(value)
                env.update({target + k[len(source):]: v for k, v in env.items() if k.startswith(source + ".")})
                continue
            if target in config_args or target.startswith(("self.config.", "self.cfg.")):
                unsupported(stmt)
            simple_attr = isinstance(stmt.targets[0], ast.Attribute) and ast.unparse(stmt.targets[0].value) == "self"
            if target in ("self.config", "self.cfg") or (prefix, target) in stacks or prefix + target.removeprefix("self.") in modules:
                unsupported(stmt)
            fallbacks = []
            resolved = assigned_scalar(value, env, fields, trace, fallbacks)
            if isinstance(value, ast.Constant) and type(value.value) is float:
                resolved = value.value
            if (isinstance(stmt.targets[0], ast.Name) or simple_attr) and type(resolved) in (float, int, bool):
                for fallback in fallbacks:
                    builder.add_note(f"{path.name}:{fallback['line']} assumed {fallback['expression']} -> {resolved}")
                env[target] = resolved
                continue
            if not simple_attr or target in env or not isinstance(value, ast.Call):
                unsupported(stmt)
            attr = prefix + target[5:]
            if qualified(value.func, imports) == "torch.nn.ModuleList":
                if len(value.args) != 1 or value.keywords or not isinstance(value.args[0], ast.ListComp):
                    unsupported(stmt)
                comp = value.args[0]
                gen = comp.generators[0]
                it = gen.iter
                if (len(comp.generators) != 1 or gen.ifs or gen.is_async or not isinstance(it, ast.Call)
                        or ast.unparse(it.func) != "range" or len(it.args) != 1 or it.keywords
                        or not isinstance(gen.target, ast.Name)
                        or any(isinstance(n, ast.Name) and n.id == gen.target.id for n in ast.walk(comp.elt))):
                    unsupported(stmt)
                count = scalar(it.args[0], env)
                if type(count) is not int or not 1 <= count <= 4096:
                    unsupported(it)
                stacks[prefix, target] = [f"{attr}.{i}" for i in range(count)]
                for item in stacks[prefix, target]:
                    declare(item, comp.elt)
            else:
                declare(attr, value)

        scopes[scope] = table, {k: v for k, v in env.items() if k.startswith("self.")}
        constructing.pop()
        prefix, env, config_args = prev

    construct("", methods, env)
    args = [a.arg for a in forward.args.posonlyargs + forward.args.args][1:]
    if forward.args.vararg or forward.args.kwarg or forward.args.kwonlyargs or set(args) != set(signature["inputs"]):
        raise ValueError("Supply an explicit shape and dtype for every forward input")
    for arg in args:
        spec = signature["inputs"][arg]
        if not isinstance(spec["shape"], list) or any(type(n) is not int or n <= 0 for n in spec["shape"]):
            raise ValueError(f"Provide positive integer input dimensions for {arg}")
        tensors[arg] = builder.add_input(arg, spec["shape"], dtype=spec["dtype"],
                                         requires_grad=spec.get("requires_grad", False),
                                         pinned_for_step=spec.get("pinned_for_step", False))
    active, visiting = {}, []
    dtype_alias = {}
    shape_alias = {}
    noncontiguous = set()

    def parameter(node):
        op = ast.unparse(node)
        return weights.get(prefix + op[5:]) if op.startswith("self.") else None

    def cast(x, target):
        text = ast.unparse(target)
        ref = dtype_alias.get(text)
        if isinstance(target, ast.Attribute) and target.attr == "dtype" and isinstance(target.value, ast.Name):
            ref = tensors.get(target.value.id)
        if ref:
            return builder.op("cast", inputs=(x,), attrs={"dtype_from": ref})
        try:
            return builder.cast(x, normalize_dtype(qualified(target, imports)))
        except ValueError:
            unsupported(target)

    def view_dim(expr):
        if isinstance(expr, ast.Name) and expr.id in shape_alias:
            return shape_alias[expr.id]
        if (isinstance(expr, ast.Subscript) and isinstance(expr.value, ast.Attribute)
                and expr.value.attr == "shape"):
            obj, axis = expr.value.value, value_of(expr.slice)
        elif (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute)
              and expr.func.attr == "size" and len(expr.args) == 1 and not expr.keywords):
            obj, axis = expr.func.value, value_of(expr.args[0])
        else:
            return value_of(expr)
        if ast.unparse(obj) not in tensors or type(axis) is not int:
            unsupported(expr)
        return dict(tensor=tensors[ast.unparse(obj)], axis=axis)

    def dropout(x, prob, training=None):
        attrs = {"p": prob}
        if training is not None:
            attrs["training"] = training
        return builder.op("dropout", inputs=(x,), attrs=attrs)

    def emit(node):
        if isinstance(node, ast.Name) and node.id in tensors:
            return tensors[node.id]
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow) and value_of(node.right) == 2:
                return builder.op("square", inputs=(emit(node.left),))
            a, b = node.left, node.right
            if isinstance(node.op, ast.MatMult):
                return builder.matmul(emit(a), emit(b))
            if isinstance(node.op, ast.Mult) and (parameter(a) or parameter(b)):
                return builder.op("weight_mul", inputs=(emit(b if parameter(a) else a),),
                                  params=(parameter(a) or parameter(b),))
            if isinstance(node.op, (ast.Mult, ast.Add, ast.Div, ast.Sub)):
                left, right = [type(value_of(t)) in (float, int) for t in (a, b)]
                if left != right and not (left and isinstance(node.op, ast.Div)):
                    return builder.op("scalar_pointwise", inputs=(emit(b if left else a),),
                                      attrs={"identity_grad": isinstance(node.op, ast.Add) or
                                             (isinstance(node.op, ast.Sub) and right)})
                if isinstance(node.op, ast.Add):
                    return builder.op("add", inputs=(emit(a), emit(b)), attrs={"require_same_shape": True})
                if isinstance(node.op, ast.Mult):
                    return builder.op("mul", inputs=(emit(a), emit(b)))
            unsupported(node)
        if not isinstance(node, ast.Call):
            unsupported(node)
        op = ast.unparse(node.func)
        attr = active.get(op, prefix + op[5:] if op.startswith("self.") else None)
        if attr in modules:
            kind, weight, bias = modules[attr]
            if kind == "local":
                return invoke(attr + ".", "forward", node)
            if len(node.args) != 1 or node.keywords:
                unsupported(node)
            x = emit(node.args[0])
            if kind == "dropout":
                return dropout(x, weight)
            if kind == "rmsnorm":
                return builder.rmsnorm(x, weight)
            return builder.linear(x, weight, bias) if kind == "linear" else builder.embedding(x, weight)
        if op.startswith("self.") and op[5:] in scopes[prefix][0]:
            return invoke(prefix, op[5:], node)
        kind = qualified(node.func, imports)
        if kind == "torch.nn.functional.dropout" and node.args:
            values = dict(zip(("p", "training", "inplace"), node.args[1:]))
            for kw in node.keywords:
                if kw.arg in values or kw.arg not in ("p", "training", "inplace"):
                    unsupported(node)
                values[kw.arg] = kw.value
            if len(node.args) > 4 or ("inplace" in values and value_of(values["inplace"]) is not False):
                unsupported(node)
            prob = probability(node, value_of(values["p"]) if "p" in values else 0.5)
            train = values.get("training")
            flag = True if train is None else None if ast.unparse(train) == "self.training" else value_of(train)
            if flag is not None and type(flag) is not bool:
                unsupported(node)
            return dropout(emit(node.args[0]), prob, flag)
        if kind in ("torch.softmax", "torch.nn.functional.softmax") and node.args:
            if len(node.args) > 2 or any(k.arg not in ("dim", "dtype") for k in node.keywords):
                unsupported(node)
            dim = node.args[1] if len(node.args) == 2 else next((k.value for k in node.keywords if k.arg == "dim"), None)
            if dim is None or value_of(dim) != -1:
                unsupported(node)
            x = emit(node.args[0])
            target = next((k.value for k in node.keywords if k.arg == "dtype"), None)
            return builder.softmax(cast(x, target) if target else x, upcast_dtype=None)
        if kind in ("torch.matmul", "torch.bmm") and len(node.args) == 2 and not node.keywords:
            return builder.matmul(emit(node.args[0]), emit(node.args[1]))
        if isinstance(node.func, ast.Attribute):
            method, obj = node.func.attr, node.func.value
            if method == "mean":
                if (not node.args and not node.keywords and isinstance(obj, ast.Call)
                        and isinstance(obj.func, ast.Attribute) and obj.func.attr == "square"
                        and not obj.args and not obj.keywords):
                    return builder.square_mean_loss(emit(obj.func.value))
                if options(node, ("dim", "keepdim")) == {"dim": -1, "keepdim": True}:
                    return builder.op("mean_last", inputs=(emit(obj),))
            if method == "to" and ((len(node.args) == 1 and not node.keywords) or
                                    (not node.args and [k.arg for k in node.keywords] == ["dtype"])):
                return cast(emit(obj), node.args[0] if node.args else node.keywords[0].value)
            if method == "pow" and len(node.args) == 1 and value_of(node.args[0]) == 2 and not node.keywords:
                return builder.op("square", inputs=(emit(obj),))
            if method in ("float", "half", "bfloat16", "square", "rsqrt", "clone", "contiguous") and not node.args and not node.keywords:
                x = emit(obj)
                if method in ("float", "half", "bfloat16"):
                    return builder.cast(x, {"float": "fp32", "half": "fp16", "bfloat16": "bf16"}[method])
                if method == "contiguous":
                    return builder.op("clone", inputs=(x,)) if x in noncontiguous else x
                return builder.op(method, inputs=(x,))
            if method in ("view", "reshape", "transpose", "permute") and not node.keywords:
                dims = node.args
                if len(dims) == 1 and isinstance(dims[0], (ast.List, ast.Tuple)):
                    dims = dims[0].elts
                sizes = [view_dim(d) for d in dims]
                if not sizes or any(type(d) is not int and not (
                        method in ("view", "reshape") and isinstance(d, dict)) for d in sizes):
                    unsupported(node)
                x = emit(obj)
                if method in ("view", "reshape"):
                    if x in noncontiguous:
                        if method == "view":
                            unsupported(node)
                        builder.add_unknown(f"{path.name}:{node.lineno} assuming reshape copies a strided tensor")
                        x = builder.op("clone", inputs=(x,))
                    if any(isinstance(d, dict) for d in sizes):
                        return builder.op("view", inputs=(x,), attrs={"source_shape": sizes})
                    return builder.view(x, sizes)
                if method == "transpose" and len(sizes) != 2:
                    unsupported(node)
                out = builder.transpose(x, *sizes) if method == "transpose" else builder.permute(x, sizes)
                noncontiguous.add(out)
                return out
        if len(node.args) == 1 and not node.keywords:
            functions = {"torch.nn.functional.silu": builder.silu, "torch.nn.functional.gelu": builder.gelu,
                         "torch.relu": builder.relu, "torch.nn.functional.relu": builder.relu}
            if kind in functions:
                return functions[kind](emit(node.args[0]))
            if kind in ("torch.rsqrt", "torch.square"):
                return builder.op(kind[6:], inputs=(emit(node.args[0]),))
        unsupported(node)

    def lower(stmt):
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Tuple):
            val, parts = stmt.value, stmt.targets[0].elts
            if isinstance(val, ast.Attribute) and val.attr == "shape":
                obj = val.value
            elif (isinstance(val, ast.Call) and isinstance(val.func, ast.Attribute)
                  and val.func.attr == "size" and not val.args and not val.keywords):
                obj = val.func.value
            else:
                unsupported(stmt)
            if ast.unparse(obj) not in tensors or not all(isinstance(x, ast.Name) for x in parts):
                unsupported(stmt)
            tensor = tensors[ast.unparse(obj)]
            for axis, part in enumerate(parts):
                shape_alias[part.id] = dict(tensor=tensor, axis=axis, rank=len(parts))
                tensors.pop(part.id, None)
                env.pop(part.id, None)
        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            key = stmt.targets[0].id
            val = stmt.value
            if isinstance(val, ast.Attribute) and val.attr == "dtype" and ast.unparse(val.value) in tensors:
                dtype_alias[key] = tensors[ast.unparse(val.value)]
                tensors.pop(key, None)
            elif type(value_of(val)) in (int, float, bool):
                env[key] = value_of(val)
                tensors.pop(key, None)
                dtype_alias.pop(key, None)
            else:
                tensors[key] = emit(val)
                env.pop(key, None)
                dtype_alias.pop(key, None)
            shape_alias.pop(key, None)
        elif isinstance(stmt, ast.For) and not stmt.orelse and isinstance(stmt.target, ast.Name) and not active:
            stack = stacks.get((prefix, ast.unparse(stmt.iter)))
            if not stack:
                unsupported(stmt)
            for item in stack:
                active[stmt.target.id] = item
                for child in selected(stmt.body):
                    lower(child)
            active.clear()
        else:
            unsupported(stmt)

    def invoke(scope, function, call):
        nonlocal prefix, env, tensors, active, dtype_alias, shape_alias
        table, values = scopes[scope]
        fn = table[function]
        if fn in visiting or len(visiting) > 24:
            unsupported(call)
        bindings = {key: emit(expr) for key, expr in bind(fn, call).items()}
        previous = prefix, env, tensors, active, dtype_alias, shape_alias
        prefix, env, tensors, active, dtype_alias, shape_alias = scope, dict(values), bindings, {}, {}, {}
        visiting.append(fn)
        builder.add_note(f"{path.name}:{call.lineno} -> {scope}{function} at {fn.lineno}")
        result = run(fn)
        visiting.pop()
        prefix, env, tensors, active, dtype_alias, shape_alias = previous
        return result

    def run(fn):
        body = statements(fn)
        if not body or not isinstance(body[-1], ast.Return) or body[-1].value is None:
            unsupported(fn)
        for stmt in selected(body[:-1]):
            lower(stmt)
        return emit(body[-1].value)

    env = dict(scopes[""][1])
    with builder.block(name, wrap_unit=group, inputs=tuple(args)):
        output = run(forward)
    graph = builder.build()
    if not graph.blocks[0].ops or graph.blocks[0].outputs != (output,):
        unsupported(forward)
    return graph
