"""Independent CPU expression for the eager no-cache triangular chunk scan."""
import json
from hashlib import sha256
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))


def reference(case):
    import torch
    from torch.nn.functional import pad

    b, s, h, d, v, c = case
    n = (s + c - 1) // c
    extra = c * n - s
    saved = {}

    def record(t):
        storage = t.untyped_storage()
        saved[storage.data_ptr()] = storage.nbytes()
        return t

    def make(*tail, dtype=torch.bfloat16):
        return torch.rand((b, s, h, *tail), requires_grad=True, dtype=dtype)

    def convert(x):
        return x.transpose(1, 2).to(dtype=torch.float32, memory_format=torch.contiguous_format)

    def unit(x):
        return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)

    with torch.autograd.graph.saved_tensors_hooks(record, lambda t: t):
        query, key, values, beta, decay = map(convert, (
            make(d), make(d), make(v), make(), make(dtype=torch.float32)))
        q = pad(unit(query) * (d ** -0.5), (0, 0, 0, extra))
        k = pad(unit(key), (0, 0, 0, extra))
        values = pad(values, (0, 0, 0, extra))
        beta = pad(beta, (0, extra)).unsqueeze(-1)
        g = pad(decay, (0, extra)).view(b, h, n, c).cumsum(-1)
        kv = (values * beta).view(b, h, n, c, v)
        kb = (k * beta).view(b, h, n, c, d)
        q, k = (a.view(b, h, n, c, d) for a in (q, k))
        mask = torch.ones(c, c, dtype=torch.bool).triu(1)
        decay_matrix = (g.unsqueeze(-1) - g.unsqueeze(-2)).masked_fill(mask, -torch.inf).exp()
        system = (kb @ k.transpose(-1, -2)) * decay_matrix
        local = (q @ k.transpose(-1, -2)) * decay_matrix
        solve = torch.linalg.solve_triangular
        values = solve(system, kv, upper=False, unitriangular=True)
        gains = solve(system, kb * g.exp().unsqueeze(-1), upper=False, unitriangular=True)
        q = q * g.exp().unsqueeze(-1)
        k = k * (g[..., -1:] - g).exp().unsqueeze(-1)
        carry = g[..., -1].exp()[..., None, None]
        state = torch.zeros(b, h, d, v)
        y = torch.zeros_like(values)
        for i in range(n):
            update = values[:, :, i] - gains[:, :, i] @ state
            y[:, :, i] = q[:, :, i] @ state + local[:, :, i] @ update
            state = state * carry[:, :, i] + k[:, :, i].transpose(-1, -2) @ update
        out = y.flatten(2, 3)[:, :, :s].transpose(1, 2).to(torch.bfloat16).contiguous()
        out.sum().backward()
    return sorted(saved.values())


def predict(case):
    from mempred import ModelGraphSpec, TrainingPlan
    from mempred.graph import MemoryGraph
    from mempred.ir import OpNode
    from mempred.ops import GraphExecContext, TensorState, emit_backward, emit_forward
    b, s, h, d, v, c = case
    spec = ModelGraphSpec.from_dict({"manifest": {"name": "scan", "parameters": []}})
    g = MemoryGraph()
    ctx = GraphExecContext(g, spec.manifest, TrainingPlan())
    for name, tail in zip("qkvbg", ((d,), (d,), (v,), (), ())):
        shape = (b, s, h, *tail)
        dtype = "fp32" if name == "g" else "bf16"
        ctx.tensors[name] = TensorState(g.temp(name, ctx.nbytes(shape, dtype)), shape, dtype)
    node = OpNode("scan", "chunk_delta", tuple("qkvbg"), ("out",), attrs={"chunk_size": c})
    state = emit_forward(ctx, node, module="synthetic")
    out = ctx.tensors["out"]
    assert out.shape == (b, s, h, v)
    ctx.grads["out"] = g.temp("dy", ctx.nbytes(out.shape, out.dtype))
    emit_backward(ctx, state, module="synthetic")
    assert set(ctx.grads) == set("qkvbg")
    return sorted(g.blocks[i].nbytes for i in set(state.saved_ids))


if __name__ == "__main__":
    path = Path(sys.argv[1])
    rows = [dict(case=case, saved=predict(case)) for case in (
        (1, 3, 2, 5, 7, 4), (2, 4, 3, 5, 7, 4), (1, 5, 2, 5, 7, 4),
        (2, 12, 3, 5, 7, 4), (1, 17, 2, 5, 7, 4), (1, 70, 2, 8, 12, 64))]
    with path.open("xb") as f:
        f.write(json.dumps(rows, sort_keys=True).encode())
    print("Sealed", sha256(path.read_bytes()).hexdigest(), flush=True)
    for row in json.loads(path.read_bytes()):
        actual = reference(row["case"])
        assert actual == row["saved"], (row, actual)
    print("Verified", len(rows))
