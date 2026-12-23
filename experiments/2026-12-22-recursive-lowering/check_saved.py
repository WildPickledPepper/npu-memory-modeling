"""Compare unique saved activation storages with independent PyTorch CPU expressions."""
import json
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from mempred import ModelGraphSpec, TrainingPlan, graph_from_source
from mempred.decoder_graph import _Decoder
from mempred.graph import MemoryGraph
from mempred.ops import GraphExecContext, TensorState, emit_backward, emit_forward


def function(root, shape):
    dep, main = root / "helper.py", root / "model.py"
    dep.write_text("""import torch
class Product(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        t = x.square()
        ctx.save_for_backward(t, x, x)
        return t * x
    @staticmethod
    def backward(ctx, dy):
        t, x, again = ctx.saved_tensors
        return dy * t + 2 * dy * x * again
""")
    main.write_text("""import torch
from helper import Product
class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        if x.shape[-1] > 1:
            return Product.apply(x)
        return x
""")
    return graph_from_source(main, dict(class_name="Net", weight_dtype="bf16", inputs=dict(
        x=dict(shape=shape, dtype="bf16", requires_grad=True))), module_sources=[dep])


def mixer(b, s, h, groups, inject):
    width = groups * h
    shapes = dict(hc_norm=[width], input_mix_weight_down=[3, width], input_mix_weight_up=[width, 3])
    if inject:
        shapes["block_inject_weight"] = [groups, width]
    params = {k + ".weight": dict(shape=v, dtype="bf16", tied_to=None) for k, v in shapes.items()}
    dims = dict(B=b, S=s, H=h, NH=1)
    dec = _Decoder({}, dict(parameters=params, layout="decoder", assumptions=[], review=[]), {}, dims, False)
    dec.block("mixer", "x")
    dec.eager_mixer = True
    mixed, gate = dec.mix("mix", "x", list(params), groups, inject)
    if inject:
        z = dec.emit("z", "view", mixed, shape=[b, s, 1, h])
        w = dec.emit("w", "view", gate, shape=[b, s, groups, 1])
        dec.emit("inject", "mul", z, w)
    return ModelGraphSpec.from_dict(dict(dims=dims, blocks=dec.blocks,
        manifest=dict(name="mix", parameters=list(dec.weights.values())),
        inputs=[dict(name="x", shape=[b, s, width], dtype="bf16", requires_grad=True)]))


def predict(root, case):
    kind, b, s, h, groups = case
    shape = [b, s, h * groups]
    model = function(root, shape) if kind == "function" else mixer(b, s, h, groups, kind == "inject")
    memory = MemoryGraph()
    ctx = GraphExecContext(memory, model.manifest, TrainingPlan(weight_dtype="bf16", compute_dtype="bf16"))
    size = ctx.nbytes(shape, "bf16")
    ctx.tensors["x"] = TensorState(memory.temp("input", size), tuple(shape), "bf16")
    states = [emit_forward(ctx, n, module=kind) for n in model.blocks[0].ops]
    saved = {sid for state in states for sid in state.saved_ids}
    out = model.blocks[0].outputs[0]
    ctx.grads[out] = memory.temp("dy", ctx.nbytes(ctx.tensors[out].shape, "bf16"))
    for state in reversed(states):
        emit_backward(ctx, state, module=kind)
    assert memory.blocks[ctx.grads["x"]].nbytes == size
    return dict(case=case, saved=sorted(memory.blocks[i].nbytes for i in saved), output=list(ctx.tensors[out].shape))


def check(row):
    import torch
    from torch.nn import functional as F

    class Product(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            t = x.square()
            ctx.save_for_backward(t, x, x)
            return t * x

        @staticmethod
        def backward(ctx, dy):
            t, x, _ = ctx.saved_tensors
            return dy * (t + 2 * x.square())

    kind, b, s, h, groups = row["case"]
    width = h * groups
    x = torch.ones(b, s, width, dtype=torch.bfloat16, requires_grad=True)
    saved, parameters = {}, set()

    def weight(*shape, dtype=torch.bfloat16):
        t = torch.ones(*shape, dtype=dtype, requires_grad=True)
        parameters.add(t.data_ptr())
        return t

    def pack(t):
        store = t.untyped_storage()
        if store.data_ptr() not in parameters:
            saved[store.data_ptr()] = store.nbytes()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        if kind == "function":
            y = Product.apply(x)
        else:
            a = x.float().view(b, s, groups, h)
            z = a * torch.rsqrt(a.square().mean(-1, keepdim=True) + 1e-6)
            z = (z.flatten(-2) * weight(width, dtype=torch.float32)).to(x.dtype)
            down = F.silu(F.linear(z, weight(3, width)) / groups)
            gate = F.linear(down, weight(width, 3)).sigmoid()
            y = (gate * z).view(b, s, groups, h).mean(-2)
            if kind == "inject":
                injection = 2 * torch.sigmoid(F.linear(z, weight(groups, width)) / groups)
                y = y.unsqueeze(-2) * injection.unsqueeze(-1)
        y.sum().backward()
    assert x.grad.shape == x.shape and list(y.shape) == row["output"]
    assert sorted(saved.values()) == row["saved"], (row, sorted(saved.values()))


if __name__ == "__main__":
    output = Path(sys.argv[1])
    with TemporaryDirectory() as directory:
        rows = [predict(Path(directory), [kind, *dims]) for kind in ("function", "mix", "inject")
                for dims in [(1, 7, 8, 2), (2, 3, 5, 4), (3, 1, 16, 3)]]
    with output.open("xb") as f:
        f.write(json.dumps(rows, sort_keys=True).encode())
    print("Sealed", sha256(output.read_bytes()).hexdigest(), flush=True)
    for row in json.loads(output.read_bytes()):
        check(row)
    print("Verified", len(rows))
