"""Freeze predictions for synthetic helper calls before running independent CPU references."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from mempred import TrainingPlan, graph_from_source
from mempred.graph import MemoryGraph
from mempred.ops import GraphExecContext, TensorState, emit_forward


SOURCE = """import torch
def transform(t, gated):
    if gated:
        return t * t.sigmoid()
    return t.square()

def repeated(x, count, gated):
    for i in range(count):
        x = transform(x, gated)
    return x

class Example(torch.nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        parts = []
        for piece in x.{mode}({size}, dim=1):
            parts.append(repeated(piece, {depth}, {gated}))
        return torch.cat(parts, dim=1).transpose(0, 1).reshape(-1, {width})
"""


def predict(path, case):
    shape = [case["batch"], case["seq"], case["width"]]
    path.write_text(SOURCE.format(**case), encoding="utf-8")
    spec = graph_from_source(path, dict(inputs=dict(x=dict(shape=shape, dtype="fp32", requires_grad=True)),
                                       weight_dtype="fp32"))
    graph = MemoryGraph()
    ctx = GraphExecContext(graph, spec.manifest, TrainingPlan(compute_dtype="fp32", weight_dtype="fp32"))
    ctx.tensors["x"] = TensorState(graph.temp("x", ctx.nbytes(shape, "fp32")), tuple(shape), "fp32")
    saved = set()
    for node in spec.blocks[0].ops:
        saved.update(emit_forward(ctx, node, module="example").saved_ids)
    out = ctx.tensors[spec.blocks[0].outputs[0]]
    return dict(**case, source=sha256(path.read_bytes()).hexdigest(), output_shape=list(out.shape),
                saved_storages=len(saved), saved_bytes=sum(graph.blocks[s].nbytes for s in saved))


def verify(prediction):
    import torch
    p = prediction
    x = torch.ones(p["batch"], p["seq"], p["width"], requires_grad=True)
    saved = {}

    def record(t):
        s = t.untyped_storage()
        saved[s.data_ptr()] = s.nbytes()
        return t

    # The target Python files were parsed, never imported. Exercise PyTorch directly.
    with torch.autograd.graph.saved_tensors_hooks(record, lambda t: t):
        parts = []
        for part in getattr(torch, p["mode"])(x, p["size"], dim=1):
            for _ in range(p["depth"]):
                part = part * torch.sigmoid(part) if p["gated"] else torch.square(part)
            parts.append(part)
        result = torch.cat(parts, 1).transpose(0, 1).reshape(-1, p["width"])
        result.sum().backward()
    assert list(result.shape) == p["output_shape"]
    assert (len(saved), sum(saved.values())) == (p["saved_storages"], p["saved_bytes"]), p
    return dict(**p, torch_version=str(torch.__version__), actual_saved_bytes=sum(saved.values()))


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    dest.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temp:
        rows = [predict(Path(temp)/"example.py", dict(mode=mode, size=size, batch=batch, seq=seq, width=width,
                                                        depth=depth, gated=gated))
                for mode in ("split", "chunk") for gated in (False, True)
                for batch, seq, width, size, depth in ((1, 7, 8, 3, 1), (2, 12, 5, 4, 2), (3, 5, 9, 8, 3))]
    data = json.dumps(rows, sort_keys=True).encode()
    with (dest / "module-predictions.json").open("xb") as f:
        f.write(data)
    digest = sha256(data).hexdigest()
    print("Before CPU execution", digest, flush=True)
    actual = [verify(r) for r in json.loads(data)]
    assert sha256((dest / "module-predictions.json").read_bytes()).hexdigest() == digest
    with (dest / "module-checks.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=actual[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(actual)
    print("Verified", len(actual))
