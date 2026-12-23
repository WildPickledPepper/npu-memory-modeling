"""Compare saved backing storages for synthetic feature branches with PyTorch CPU."""
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from mempred import ModelGraphSpec, TrainingPlan
from mempred.graph import MemoryGraph
from mempred.ir import OpNode
from mempred.ops import GraphExecContext, TensorState, emit_backward, emit_forward


def predict(kind, size):
    spec = ModelGraphSpec.from_dict({"manifest": {"name": "toy", "parameters": []}})
    g = MemoryGraph()
    ctx = GraphExecContext(g, spec.manifest, TrainingPlan(weight_dtype="fp32", compute_dtype="fp32"))
    shape = (2, size, 3, 3)
    ctx.tensors["x"] = TensorState(g.temp("x", ctx.nbytes(shape, "fp32")), shape, "fp32")
    states = []

    def op(key, name, inputs, **kwargs):
        node = OpNode(key, name, inputs, (key,), attrs=kwargs)
        states.append(emit_forward(ctx, node, module="toy"))
        return key

    if kind == "mask":
        mask = (2, size, 3, 1)
        rows = (size, 3)
        ctx.tensors["mask"] = TensorState(g.temp("mask", ctx.nbytes(mask, "bool")), mask, "bool", False)
        ctx.tensors["rows"] = TensorState(g.temp("rows", ctx.nbytes(rows, "fp32")), rows, "fp32")
        y = op("scatter", "masked_scatter", ("x", "mask", "rows"))
    elif kind == "normalize":
        y = "x"
        for i in range(5):
            y = op(str(i), "divide_sum", (y,), dim=-2 if i % 2 == 0 else -1)
    elif kind == "sink":
        y = op("max", "subtract_max", ("x",))
        y = op("softmax", "softmax", (y,))
    else:
        y = op("root", "signed_sqrt", ("x",))
        y = op("gate", "sigmoid", (y,))
    ctx.grads[y] = g.temp("dy", ctx.nbytes(shape, "fp32"))
    for state in reversed(states):
        emit_backward(ctx, state, module="toy")
    saved = {bid for state in states for bid in state.saved_ids}
    return dict(kind=kind, size=size, saved=sorted(g.blocks[i].nbytes for i in saved),
                gradients={k: g.blocks[v].nbytes for k, v in ctx.grads.items()})


def reference(row):
    import torch
    kind, s = row["kind"], row["size"]
    x = torch.rand(2, s, 3, 3, requires_grad=True)
    inputs = {"x": x}
    saved = {}

    def pack(t):
        storage = t.untyped_storage()
        saved[storage.data_ptr()] = storage.nbytes()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
        if kind == "mask":
            mask = torch.zeros(2, s, 3, 1, dtype=torch.bool)
            mask[0, :, 0] = True
            inputs["rows"] = torch.ones(s, 3, requires_grad=True)
            y = x.masked_scatter(mask, inputs["rows"])
        elif kind == "normalize":
            y = x
            for dim in [-2, -1, -2, -1, -2]:
                y = y / (y.sum(dim=dim, keepdim=True) + 1e-6)
        elif kind == "sink":
            y = (x - x.max(dim=-1, keepdim=True).values).softmax(-1)
        else:
            y = torch.sigmoid(x.abs().clamp_min(1e-6).sqrt() * x.sign())
        y.sum().backward()
    assert sorted(saved.values()) == row["saved"], (row, sorted(saved.values()))
    assert {k: v.grad.numel()*v.grad.element_size() for k, v in inputs.items()} == row["gradients"]


if __name__ == "__main__":
    path = Path(sys.argv[1])
    rows = [predict(kind, s) for kind in ("mask", "normalize", "sink", "gate") for s in (1, 5, 17)]
    with path.open("xb") as f:
        f.write(json.dumps(rows, sort_keys=True).encode())
    print("Sealed", sha256(path.read_bytes()).hexdigest(), flush=True)
    for row in json.loads(path.read_bytes()):
        reference(row)
    print("Verified", len(rows))
