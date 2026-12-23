"""Lower straight-line autograd.Function bodies to ordinary IR primitives."""
import ast

from .ir import OpNode


def compile_function(cls, arity, reject):
    methods = {f.name: f for f in cls.body if isinstance(f, ast.FunctionDef)}
    if (cls.decorator_list or set(methods) != {"forward", "backward"}
            or sum(isinstance(n, ast.FunctionDef) for n in cls.body) != 2):
        reject(cls)
    saved = []
    program = {}
    for stage in ("forward", "backward"):
        fn = methods[stage]
        args = fn.args
        names = [p.arg for p in args.posonlyargs + args.args]
        if (args.vararg or args.kwarg or args.kwonlyargs or args.defaults
                or len(names) != (arity + 1 if stage == "forward" else 2)
                or [ast.unparse(d) for d in fn.decorator_list] != ["staticmethod"]):
            reject(fn)
        ctx = names[0]
        env = {k: f"in{i}" for i, k in enumerate(names[1:])} if stage == "forward" else {names[1]: "dy"}
        ops = []

        def emit(expr):
            if isinstance(expr, ast.Name) and expr.id in env:
                return env[expr.id]
            attrs = {}
            if isinstance(expr, ast.BinOp):
                kind = {ast.Add: "add", ast.Mult: "mul", ast.MatMult: "matmul"}.get(type(expr.op))
                if kind is None:
                    reject(expr)
                if isinstance(expr.op, (ast.Mult, ast.Add)) and any(
                        isinstance(a, ast.Constant) and type(a.value) in (float, int)
                        for a in (expr.left, expr.right)):
                    kind = "scalar_pointwise"
                    inputs = [emit(expr.right if isinstance(expr.left, ast.Constant) else expr.left)]
                else:
                    inputs = [emit(expr.left), emit(expr.right)]
                    if kind == "add":
                        attrs["require_same_shape"] = True
            elif isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute) and not expr.keywords:
                kind = expr.func.attr
                if kind not in ("sigmoid", "square", "clone", "relu", "contiguous", "rsqrt", "silu"):
                    reject(expr)
                if expr.args:
                    if len(expr.args) != 1 or ast.unparse(expr.func.value) not in ("torch", "torch.nn.functional", "F"):
                        reject(expr)
                    inputs = [emit(expr.args[0])]
                else:
                    inputs = [emit(expr.func.value)]
            else:
                reject(expr)
            out = f"{stage}_{len(ops)}"
            ops.append(dict(id=out, op=kind, inputs=inputs, outputs=[out], attrs=attrs, line=expr.lineno))
            return out

        for stmt in fn.body[:-1]:
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                continue
            if (stage == "forward" and isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
                    and ast.unparse(stmt.value.func) == ctx + ".save_for_backward" and not stmt.value.keywords):
                if saved:
                    reject(stmt)
                saved.extend(emit(arg) for arg in stmt.value.args)
                continue
            if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
                reject(stmt)
            lhs = stmt.targets[0]
            if (stage == "backward" and isinstance(stmt.value, ast.Subscript)
                    and ast.unparse(stmt.value.value) == ctx + ".saved_tensors"):
                index = stmt.value.slice
                if (not isinstance(lhs, ast.Name) or not isinstance(index, ast.Constant)
                        or type(index.value) is not int or not 0 <= index.value < len(saved)):
                    reject(stmt)
                env[lhs.id] = saved[index.value]
            elif stage == "backward" and ast.unparse(stmt.value) == ctx + ".saved_tensors":
                if not isinstance(lhs, (ast.List, ast.Tuple)) or len(lhs.elts) != len(saved):
                    reject(stmt)
                for target, value in zip(lhs.elts, saved):
                    if not isinstance(target, ast.Name):
                        reject(target)
                    env[target.id] = value
            elif isinstance(lhs, ast.Name):
                env[lhs.id] = emit(stmt.value)
            else:
                reject(stmt)
        ret = fn.body[-1]
        if not isinstance(ret, ast.Return) or not ret.value:
            reject(ret)
        if stage == "forward":
            program["result"] = emit(ret.value)
        else:
            values = ret.value.elts if isinstance(ret.value, ast.Tuple) else [ret.value]
            if len(values) != arity:
                reject(ret)
            program["gradients"] = [None if isinstance(v, ast.Constant) and v.value is None else emit(v)
                                    for v in values]
        program[stage] = ops
    return dict(program, saved=saved, implementation=cls.name)


def _execute(ctx, node, stage, tensors, module, prefix):
    from .ops import emit_forward
    local = ctx.clone_for_recompute({})
    local.tensors = dict(tensors)
    for item in node.attrs[stage]:
        primitive = OpNode.from_dict(item)
        if primitive.op not in {"mul", "matmul", "add", "scalar_pointwise", "sigmoid", "square",
                                "clone", "relu", "contiguous", "rsqrt", "silu"}:
            raise ValueError(f"{node.id}: unsupported autograd primitive {primitive.op}")
        emit_forward(local, primitive, module=module, prefix=prefix + ".")
    return local.tensors


def forward(ctx, node, module, prefix):
    from .ops import OpSavedState, TensorState
    values = _execute(ctx, node, "forward", {f"in{i}": ctx.tensors[n] for i, n in enumerate(node.inputs)},
                      module, prefix)
    out = values[node.attrs["result"]]
    ctx.tensors[node.outputs[0]] = TensorState(out.block_id, out.shape, out.dtype,
        any(ctx.tensors[k].requires_grad for k in node.inputs), out.stride, out.storage_offset)
    kept = {k: values[k] for k in node.attrs["saved"]}
    ids = list(dict.fromkeys(t.block_id for t in kept.values() if t.block_id is not None))
    if not ctx.plan.inference_only:
        ctx.saved_storage.update(ids)
    return OpSavedState(node, ids, dict(kept=kept))


def backward(ctx, state, module):
    from .ops import TensorState
    node = state.node
    out = ctx.tensors[node.outputs[0]]
    grad = ctx.grads.pop(node.outputs[0], None)
    if grad is None:
        return
    inputs = dict(state.extra["kept"], dy=TensorState(grad, out.shape, out.dtype, False))
    ctx.g.emit(node.id + ".backward.enter", module=module, inputs=[grad, *state.saved_ids])
    values = _execute(ctx, node, "backward", inputs, module, node.id)
    result_ids = [values[k].block_id for k in node.attrs["gradients"] if k is not None]
    ctx.g.emit(node.id + ".backward.exit", module=module,
               inputs=list(dict.fromkeys([grad, *state.saved_ids, *result_ids])))
    for name, key in zip(node.inputs, node.attrs["gradients"], strict=True):
        if key is None:
            continue
        result, original = values[key], ctx.tensors[name]
        if result.shape != original.shape or result.dtype != original.dtype:
            raise ValueError(f"{node.id}: gradient shape or dtype mismatch for {name}")
        ctx.accumulate_tensor_grad(name, result.block_id, module)
