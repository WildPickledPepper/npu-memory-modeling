"""Test the ordinary-module path without decoder templates or historical model inputs."""
import json
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from mempred import TrainingPlan, graph_from_source
from mempred.graph import MemoryGraph
from mempred.ops import GraphExecContext, TensorState, emit_backward, emit_forward


ENTRY = """import torch
from transforms import transform as block
raise RuntimeError("parse only")
class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        width = x.size(-1)
        odd = width % 2 == 1
        left, mid, right = x.split([1, width - 2, 1], dim=-1)
        pieces = []
        pieces.append(left)
        pieces.append(block(mid, odd))
        pieces.append(right)
        y = torch.cat(pieces, dim=-1)
        return y.transpose(0, 1).reshape(-1, width)
"""
HELPER = """from ops_local import Cubic
def transform(t, odd):
    if odd:
        return Cubic.apply(t)
    for j in range(2):
        t = t * t.sigmoid()
    return t
"""
CUSTOM = """from torch.autograd import Function
class Cubic(Function):
    @staticmethod
    def forward(ctx, t):
        square = t * t
        ctx.save_for_backward(t, square)
        return square * t
    @staticmethod
    def backward(ctx, grad):
        t, square = ctx.saved_tensors
        return grad * square + 2 * grad * t * t
"""


def predict(root, shape, dtype):
    paths = [root / name for name in ("entry.py", "transforms.py", "ops_local.py")]
    for path, source in zip(paths, (ENTRY, HELPER, CUSTOM)):
        path.write_bytes(source.encode())
    signature = dict(class_name="Toy", weight_dtype=dtype,
                     inputs=dict(x=dict(shape=shape, dtype=dtype, requires_grad=True)))
    ir = graph_from_source(paths[0], signature, module_sources=paths[1:])
    ctx = GraphExecContext(MemoryGraph(), ir.manifest, TrainingPlan(weight_dtype=dtype, compute_dtype=dtype))
    bid = ctx.g.temp("x", ctx.nbytes(shape, dtype), shape=tuple(shape), dtype=dtype)
    ctx.tensors["x"] = TensorState(bid, tuple(shape), dtype)
    states = [emit_forward(ctx, n, module="toy") for n in ir.blocks[0].ops]
    saved = {i for state in states for i in state.saved_ids}
    name, = ir.blocks[0].outputs
    output = ctx.tensors[name]
    cat = next(s.node.outputs[0] for s in states if s.node.op == "cat")
    ctx.grads[name] = ctx.g.temp("dy", ctx.nbytes(output.shape, dtype), shape=output.shape, dtype=dtype)
    for state in reversed(states):
        emit_backward(ctx, state, module="toy")
    return dict(shape=shape, dtype=dtype, saved=sorted(ctx.g.blocks[i].nbytes for i in saved),
                result=list(output.shape), stride=list(output.stride),
                shared=ctx.tensors[cat].block_id == output.block_id, dx=ctx.g.blocks[ctx.grads["x"]].nbytes,
                input_saved=bid in saved, custom=any(s.node.op == "autograd" for s in states))


def check(row):
    import torch

    class Cube(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            square = x.square()
            ctx.save_for_backward(x, square)
            return x * square

        @staticmethod
        def backward(ctx, dy):
            x, square = ctx.saved_tensors
            return dy * (square + 2 * x.square())

    def identity(tensor):
        return tensor.untyped_storage().data_ptr()

    saved = {}

    def record(tensor):
        saved[identity(tensor)] = tensor.untyped_storage().nbytes()
        return tensor

    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[row["dtype"]]
    x = torch.ones(row["shape"], requires_grad=True, dtype=dtype)
    with torch.autograd.graph.saved_tensors_hooks(record, lambda t: t):
        center = x[..., 1:-1]
        if x.shape[-1] % 2:
            center = Cube.apply(center)
        else:
            center = center * torch.sigmoid(center)
            center = center * torch.sigmoid(center)
        cat = torch.cat([x[..., :1], center, x[..., -1:]], -1)
        y = cat.transpose(0, 1).reshape(-1, x.shape[-1])
        y.sum().backward()
    actual = dict(shape=list(x.shape), dtype=row["dtype"], saved=sorted(saved.values()),
                  result=list(y.shape), stride=list(y.stride()), shared=identity(cat) == identity(y),
                  dx=x.grad.untyped_storage().nbytes(), input_saved=identity(x) in saved, custom=bool(x.shape[-1] % 2))
    if actual != row:
        raise AssertionError((row, actual))


if __name__ == "__main__":
    path = Path(sys.argv[1])
    with TemporaryDirectory() as root:
        rows = [predict(Path(root), [b, s, d], dtype)
                for b, s in ((1, 1), (1, 7), (2, 3), (4, 1))
                for d in (3, 4, 7, 12) for dtype in ("bf16", "fp32")]
    with path.open("xb") as stream:
        stream.write(json.dumps(rows, sort_keys=True).encode())
    digest = sha256(path.read_bytes()).hexdigest()
    print("Sealed", digest, flush=True)
    for row in json.loads(path.read_bytes()):
        check(row)
    assert digest == sha256(path.read_bytes()).hexdigest()
    print("Verified", len(rows))
