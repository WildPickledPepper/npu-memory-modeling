"""Isolated reference calls only. Inputs are anonymous shape/stride descriptions."""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_npu as npu

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2026-12-24-a2-operators"))
import probe


def operand(spec):
    shape, stride, dtype, grad, offset = spec
    dt = {"bf16": torch.bfloat16, "fp32": torch.float32, "bool": torch.bool,
          "int64": torch.int64, "int32": torch.int32}[dtype]
    size = 1 + offset + sum((n-1)*s for n, s in zip(shape, stride))
    if not 0 < size <= 2**30 or min(stride) < 0 or min(shape) < 1:
        raise ValueError("Unexpected physical storage")
    return torch.full((size,), 0 if dt == torch.bool else 1, dtype=dt, device=probe.DEVICE).as_strided(
        shape, stride, offset).requires_grad_(grad)


def sample(i, spec):
    op, inputs, params, attrs, outputs = spec
    args = [operand(s) for s in inputs]
    name = str(i)
    t = probe.tensor
    x = args[0] if args else None
    if op == "expert":
        # The balanced group sizes are a scenario. Process dX and dW separately.
        groups, n, k = params[0]
        rows = x.shape[0]
        counts = torch.tensor([rows//groups + (j < rows % groups) for j in range(groups)],
                              dtype=torch.long, device=x.device)
        def grouped(a, w, kind):
            return npu.npu_grouped_matmul([a], [w], group_list=counts, group_list_type=1,
                                          split_item=3 if kind else 2, group_type=kind)[0]
        dy = t(rows, n, grad=False)
        with torch.no_grad():
            w = torch.empty((groups, k, n), device=x.device, dtype=x.dtype)
            probe.measure(name, "forward", lambda: grouped(x, w, 0))
            probe.measure(name, "dx", lambda: grouped(dy, w.transpose(1, 2), 0))
            del w
            probe.measure(name, "dw", lambda: grouped(x.T, dy, 2))
        return
    if op in ("vocab_tile", "token_tile"):
        m = attrs["rows"]
        k, n = attrs["hidden"], attrs["width"]
        with torch.no_grad():
            h, w, tile = t(m, k), t(n, k), t(m, n)
            probe.measure(name, "forward", lambda: torch.mm(h, w.t(), out=tile))
            probe.measure(name, "dw", lambda: torch.mm(tile.t(), h))
            if op == "vocab_tile":
                dx = t(m, k, dtype=torch.float32)
                probe.measure(name, "dx", lambda: torch.addmm(dx, tile, w, out=dx))
            else:
                probe.measure(name, "dx", lambda: torch.mm(tile, w))
                with torch.enable_grad():
                    probe.case(name+".ce", F.cross_entropy, tile.float().requires_grad_(), probe.ids(m))
        return
    if op == "host_lookup":
        # Host table allocation is outside allocated. Probe device-side row preparation.
        probe.measure(name, "forward", lambda: torch.unique(x.flatten(), return_inverse=True))
        return
    if op == "index_select_tokens":
        b, s, _ = x.shape
        heads, width = attrs["heads"], attrs["width"]
        grouped = attrs["method"] == "compressed"
        length = (s+attrs["group"]-1)//attrs["group"] if grouped else s
        count = min(length, attrs["budget"]//attrs["group"]) if grouped else attrs["top"]
        with torch.no_grad():
            q = t(b, s, heads, width, dtype=torch.float32)
            k = t(b, length, width, dtype=torch.float32)
            probe.measure(name, "scores", lambda: q.flatten(1, 2) @ k.transpose(-1, -2))
            scores = t(b, s, heads, length, dtype=torch.float32)
            probe.measure(name, "reduce", lambda: scores.sum(2))
            reduced = t(b, s, length, dtype=torch.float32)
            probe.measure(name, "topk", lambda: reduced.topk(count))
        return
    if op == "chunk_delta":
        b, s, heads, d = args[2].shape
        c = attrs["chunk_size"]
        # Pairwise products, triangular system and one recurrent state update.
        shape = (b, heads, (s+c-1)//c, c)
        def fp(*dims):
            return t(*dims, dtype=torch.float32)
        def pairs(q, k, g):
            z = g.cumsum(-1)
            return (F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).transpose(-1, -2)) * (
                z.unsqueeze(-1)-z.unsqueeze(-2)).tril().exp().tril()
        probe.case(name+".pair", pairs, fp(*shape, d), fp(*shape, d), fp(*shape))
        probe.case(name+".solve", lambda a, v: a @ v, fp(*shape, c), fp(*shape, d))
        probe.case(name+".scan", lambda k, v, old: old + k.transpose(-1, -2) @ v,
                   fp(b, heads, c, d), fp(b, heads, c, d), fp(b, heads, d, d))
        return
    if op in ("causal_mask", "mask_rope"):
        b, _, s, _ = outputs[0]
        def mask():
            row = torch.arange(s, device=probe.DEVICE)
            keep = (row[:, None] >= row[None, :]).expand(b, 1, s, s)
            return torch.where(keep, 0., -1e4).bfloat16()
        probe.measure(name, "forward", mask)
        return
    if op == "bilinear_grid":
        coords = t(x.shape[0], 4, dtype=torch.float32, grad=False)
        probe.measure(name, "forward", lambda: (coords.floor().long(), (coords-coords.floor()).unsqueeze(-1)))
        return
    if op == "rotary":
        size = x.shape[-1]
        coeff = [t(1, 1, x.shape[-2], size, grad=False) for _ in range(2)]
        def rotary(a):
            left, right = a.chunk(2, -1)
            return a*coeff[0] + torch.cat((-right, left), -1)*coeff[1]
        probe.case(name, rotary, x)
        return
    if op == "embedding":
        args.append(t(*params[0]))
    elif op in ("linear", "rmsnorm", "weight_mul", "append_sink", "group_linear", "stream_projection"):
        args.extend(t(*shape) for shape in params)
    elif op == "delta_decay":
        args.extend(t(*shape, dtype=torch.float32) for shape in params)
    elif op == "masked_scatter":
        args[1].zero_()
        args[1].reshape(-1)[:args[2].shape[0]] = True
    elif op == "lookup_ids":
        args.append(probe.ids(32, attrs["top"]))
    elif op == "gather_rows":
        args = [x, torch.arange(x.numel()//x.shape[-1], device=x.device).repeat_interleave(args[1].shape[-1])]

    def run(a, *rest):
        if op == "attention":
            mask = rest[2] if len(rest) > 2 else None
            return npu.npu_fusion_attention(a, rest[0], rest[1], a.shape[1], "BNSD",
                       scale=a.shape[-1]**-0.5, atten_mask=mask, keep_prob=1.0)[0]
        if op == "matmul":
            return a @ (rest[0].transpose(-1, -2) if attrs.get("transpose_b") else rest[0])
        if op == "embedding":
            return F.embedding(a, rest[0])
        if op == "linear":
            return F.linear(a, *rest)
        if op == "rmsnorm":
            z = a.float()
            norm = (z*(z.square().mean(-1, keepdim=True)+1e-6).rsqrt()).to(a.dtype)
            return norm*rest[0] if rest else norm
        if op == "silu_mul":
            return F.silu(a)*rest[0]
        if op in ("mul", "weight_mul"):
            return a*rest[0]
        if op in ("rsqrt", "sigmoid", "square"):
            return getattr(torch, op)(a)
        if op == "signed_sqrt":
            return a.sign()*a.abs().clamp(min=1e-6).sqrt()
        if op == "delta_decay":
            return -rest[1].exp()*F.softplus(a+rest[0])
        if op == "split":
            return a.split(attrs["sizes"], dim=attrs["dim"])
        if op == "contiguous":
            return a.contiguous()
        if op == "reshape":
            return a.reshape(outputs[0])
        if op == "softmax":
            return a.softmax(-1)
        if op == "repeat_kv":
            b, heads, seq, d = a.shape
            return a[:, :, None].expand(b, heads, attrs["num_heads"]//heads, seq, d).reshape(outputs[0])
        if op == "gather_rows":
            return a.reshape(-1, a.shape[-1]).index_select(0, rest[0])
        if op == "lookup_ids":
            return rest[0][a]
        if op == "masked_scatter":
            return torch.masked_scatter(a, *rest)
        if op == "index_mask":
            return torch.zeros(outputs[0], dtype=torch.bool, device=a.device).scatter_(-1, a.long()[:,None], True)
        if op == "ngram_ids":
            padded = F.pad(a, (attrs["order"]-1, 0))
            factors = torch.arange(1, attrs["heads"]+1, device=a.device)
            mixed = padded
            rows = []
            for j in range(1, attrs["order"]):
                mixed = mixed*31 + padded.roll(j, 1)
                rows.append((mixed.unsqueeze(-1)*factors)%127)
            return torch.cat(rows, -1)[:, attrs["order"]-1:]
        if op == "group_linear":
            return torch.einsum("...gi,goi->...go", a, rest[0].reshape(attrs["groups"], -1, a.shape[-1]))
        if op == "stream_projection":
            return F.linear(a, rest[0].float())*rest[2][0] + rest[1]
        if op == "append_sink":
            return torch.cat((a, rest[0][None,:,None,None].expand(*a.shape[:-1], 1)), -1)
        if op == "subtract_max":
            return a-a.max(-1, keepdim=True).values
        if op == "divide_sum":
            return a/(a.sum(attrs["dim"], keepdim=True)+1e-6)
        if op == "dropout":
            return F.dropout(a, attrs.get("p", 0.1))
        if op == "cross_entropy":
            return F.cross_entropy(a.flatten(0, -2).float(), rest[0].flatten())
        if op == "masked_scores":
            return a.masked_fill(rest[0], -1e4) if rest[0].dtype == torch.bool else a+rest[0]
        if op == "blocked":
            return ~a
        if op == "epsilon":
            return a+1e-6
        if op == "scale":
            return a*0.125
        raise ValueError(op)
    probe.case(name, run, *args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()
    probe.DEVICE = torch.device("npu", args.device)
    torch.npu.set_device(probe.DEVICE)
    probe.marker("env", hardware=torch.npu.get_device_name(probe.DEVICE), torch=torch.__version__,
                 torch_npu=npu.__version__, hf32=torch.npu.matmul.allow_hf32)
    for i, spec in enumerate(json.loads(args.manifest.read_bytes())):
        if args.only and spec[0] not in args.only:
            continue
        probe.marker("sample", index=i)
        try:
            sample(i, spec)
        except Exception as exc:
            probe.marker("failed", index=i, reason=str(exc).splitlines()[0][:140])
        if spec[0] in ("expert", "chunk_delta", "embedding"):
            torch.npu.empty_cache()
    probe.marker("done")
