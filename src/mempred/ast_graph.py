"""Conservative lowering of a small, statically resolvable torch.nn source subset."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from .source_integrity import read_complete

from .facts import scalar
from .ir import ModelGraphBuilder, ModelGraphSpec
from .schema import normalize_dtype


def graph_from_source(path: Path, signature: dict) -> ModelGraphSpec:
    """Build an executable graph or stop at the first unsupported expression."""
    content = read_complete(path)
    tree = ast.parse(content)
    name = signature["class_name"]
    config = signature["config"]
    dtype = normalize_dtype(signature["weight_dtype"])
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name]
    if len(classes) != 1 or classes[0].decorator_list:
        raise ValueError(f"Expected one undecorated model class {name}")
    methods = {n.name: n for n in classes[0].body if isinstance(n, ast.FunctionDef)}
    init, forward = methods["__init__"], methods["forward"]
    builder = ModelGraphBuilder(name)
    builder.add_source_file(path.name)
    builder.add_note("source_sha256=" + hashlib.sha256(content).hexdigest())
    builder.add_note("signature_sha256=" + hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest())
    group = signature.get("wrap_unit", name)
    env = {f"{prefix}.{key}": v for key, v in config.items() for prefix in ("cfg", "config", "self.config")}
    modules, tensors, stacks, imports = {}, {}, {}, {}

    def unsupported(node):
        raise ValueError(f"{path.name}:{node.lineno}: needs review: {ast.unparse(node)[:120]}")

    def qualified(node):
        parts = ast.unparse(node).split(".")
        return ".".join([imports.get(parts[0], parts[0]), *parts[1:]])

    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                imports[alias.asname or alias.name.split(".")[0]] = alias.name if alias.asname else alias.name.split(".")[0]
        if isinstance(stmt, ast.ImportFrom):
            for alias in stmt.names:
                imports[alias.asname or alias.name] = f"{stmt.module}.{alias.name}"

    def declare(attr, call):
        if not isinstance(call, ast.Call) or attr in modules:
            unsupported(call)
        kind = qualified(call.func)
        if kind not in ("torch.nn.Linear", "torch.nn.Embedding"):
            unsupported(call)
        fields = ("in_features", "out_features", "bias") if kind.endswith(".Linear") else ("num_embeddings", "embedding_dim")
        if len(call.args) > len(fields):
            unsupported(call)
        opts = {k: scalar(v, env) for k, v in zip(fields, call.args)}
        for kw in call.keywords:
            if kw.arg not in fields or kw.arg in opts:
                unsupported(kw)
            opts[kw.arg] = scalar(kw.value, env)
        a, b = (opts.get(k) for k in fields[:2])
        if type(a) is not int or type(b) is not int or min(a, b) <= 0 or type(opts.get("bias", True)) is not bool:
            unsupported(call)
        linear = kind.endswith(".Linear")
        weight = builder.add_param(attr + ".weight", group, (b, a) if linear else (a, b),
                                   dtype=dtype, role="fc" if linear else "embed")
        bias = builder.add_param(attr + ".bias", group, (b,), dtype=dtype) if linear and opts.get("bias", True) else None
        modules[attr] = (linear, weight, bias)

    def statements(fn):
        if fn.decorator_list:
            unsupported(fn)
        return [s for s in fn.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant)
                                           and isinstance(s.value.value, str))]

    for stmt in statements(init):
        if isinstance(stmt, ast.Expr) and ast.unparse(stmt.value) == "super().__init__()":
            continue
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            unsupported(stmt)
        target, value = ast.unparse(stmt.targets[0]), stmt.value
        if target == "self.config" and ast.unparse(value) in ("cfg", "config"):
            continue
        if isinstance(stmt.targets[0], ast.Name) and type(scalar(value, env)) in (int, bool):
            env[target] = scalar(value, env)
            continue
        if not target.startswith("self.") or not isinstance(value, ast.Call):
            unsupported(stmt)
        attr = target[5:]
        if target in stacks or attr in modules:
            unsupported(stmt)
        if qualified(value.func) == "torch.nn.ModuleList":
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
            stacks[target] = [f"{attr}.{i}" for i in range(count)]
            for item in stacks[target]:
                declare(item, comp.elt)
        else:
            declare(attr, value)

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
    active = {}

    def emit(node):
        if isinstance(node, ast.Name) and node.id in tensors:
            return tensors[node.id]
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return builder.add(emit(node.left), emit(node.right))
        if not isinstance(node, ast.Call) or node.keywords:
            unsupported(node)
        if isinstance(node.func, ast.Attribute) and node.func.attr == "mean" and not node.args:
            sq = node.func.value
            if (isinstance(sq, ast.Call) and isinstance(sq.func, ast.Attribute)
                    and sq.func.attr == "square" and not sq.args and not sq.keywords):
                return builder.square_mean_loss(emit(sq.func.value))
        if len(node.args) != 1:
            unsupported(node)
        op = ast.unparse(node.func)
        attr = active.get(op, op.removeprefix("self.") if op.startswith("self.") else None)
        if attr in modules:
            linear, weight, bias = modules[attr]
            x = emit(node.args[0])
            return builder.linear(x, weight, bias) if linear else builder.embedding(x, weight)
        functions = {"torch.nn.functional.silu": builder.silu, "torch.nn.functional.gelu": builder.gelu,
                     "torch.relu": builder.relu, "torch.nn.functional.relu": builder.relu}
        fn = functions.get(qualified(node.func))
        if fn:
            return fn(emit(node.args[0]))
        unsupported(node)

    def lower(stmt):
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            tensors[stmt.targets[0].id] = emit(stmt.value)
        elif isinstance(stmt, ast.For) and not stmt.orelse and isinstance(stmt.target, ast.Name) and not active:
            stack = stacks.get(ast.unparse(stmt.iter))
            if not stack:
                unsupported(stmt)
            for item in stack:
                active[stmt.target.id] = item
                for child in stmt.body:
                    lower(child)
            active.clear()
        else:
            unsupported(stmt)

    body = statements(forward)
    if not body or not isinstance(body[-1], ast.Return) or body[-1].value is None:
        unsupported(forward)
    with builder.block(name, wrap_unit=group, inputs=tuple(args)):
        for stmt in body[:-1]:
            lower(stmt)
        output = emit(body[-1].value)
    graph = builder.build()
    if not graph.blocks[0].ops or graph.blocks[0].outputs != (output,):
        unsupported(body[-1])
    return graph
