"""Isolated implementation variants for the anonymized local operand inventory."""
import argparse
import json
from pathlib import Path
import torch
import torch.nn.functional as F
import probe


def variant(i, op, specs, attrs):
    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32, "int64": torch.int64}
    args = []
    for shape, stride, dt, grad in specs:
        if sum((n-1)*s for s, n in zip(stride, shape)) >= 2**28:
            raise ValueError("Unexpected operand extent")
        x = torch.empty_strided(shape, stride, device=probe.DEVICE, dtype=dtype[dt])
        x.fill_(1)
        args.append(x.requires_grad_(grad))

    def run(x, *other):
        if op == "linear":
            return F.linear(x, *other)
        if op == "rmsnorm":
            z = x.float()
            normalized = (z * (z.square().mean(-1, keepdim=True)+1e-6).rsqrt()).to(x.dtype)
            return normalized*other[0] if other else normalized
        if op == "layer_norm":
            return F.layer_norm(x, (x.shape[-1],), *other)
        if op in ("conv1d", "conv3d"):
            return getattr(F, op)(x, *other, **attrs)
        if op == "repeat_kv":
            b, heads, s, d = x.shape
            n = attrs["num_heads"]
            return x[:, :, None].expand(b, heads, n//heads, s, d).reshape(b, n, s, d)
        if op == "cast":
            return x.to(torch.float32 if attrs["dtype"] == "fp32" else torch.bfloat16)
        if op == "softmax":
            return x.softmax(-1, dtype=torch.float32 if attrs.get("upcast_dtype", "fp32") else x.dtype)
        if op == "expand":
            return x.expand(attrs["shape"])
        if op == "slice":
            dim = attrs["dim"]
            start = attrs.get("start", 0)
            return x.narrow(dim, start, attrs.get("end", x.shape[dim])-start)
        if op == "contiguous":
            return x.contiguous()
        if op in ("rsqrt", "square", "sigmoid"):
            return getattr(torch, op)(x)
        if op in ("silu", "relu", "gelu"):
            return getattr(F, op)(x)
        if op in ("weight_mul", "mul"):
            return x*other[0]
        if op == "add":
            return x+other[0]
        if op == "silu_mul":
            return F.silu(x)*other[0]
        if op == "scalar_pointwise":
            return x*0.125
        if op == "mean_last":
            return x.mean(-1, keepdim=True)
        if op in ("sum_dim", "mean_dim"):
            return getattr(x, op.split("_")[0])(attrs["dim"])
        if op == "topk":
            return x.topk(attrs["k"])
        if op == "gather_last":
            return x.gather(-1, other[0])
        if op == "cat":
            return torch.cat((x, *other), attrs["dim"])
        if op == "divide_sum":
            return x/(x.sum(attrs["dim"], keepdim=True)+1e-6)
        if op == "dropout":
            return F.dropout(x, attrs["p"])
        raise ValueError(op)
    probe.case(f"variant.{i}", run, *args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("spec", type=Path)
    args = parser.parse_args()
    probe.DEVICE = torch.device("npu", args.device)
    torch.npu.set_device(probe.DEVICE)
    probe.marker("env", hardware=torch.npu.get_device_name(probe.DEVICE), torch=torch.__version__,
                 torch_npu=probe.npu.__version__, hf32=torch.npu.matmul.allow_hf32)
    for i, site in enumerate(json.loads(args.spec.read_bytes())):
        variant(i, *site)
    probe.marker("done")
