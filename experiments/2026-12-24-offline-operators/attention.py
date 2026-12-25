"""Isolate rank-local attention products, retaining both operand strides."""
import argparse
import json
from math import prod
from pathlib import Path

import torch
import probe


def product(i, spec):
    a, sa, b, sb, transpose, dtype = spec
    if (dtype != "bf16" or len(a) != 4 or a[:2] != b[:2] or
            any(len(shape) != len(stride) or min(shape) <= 0 or min(stride) < 0
                or sum((d-1)*s for d, s in zip(shape, stride)) >= 2**30
                for shape, stride in ((a, sa), (b, sb)))
            or prod(a[:-1])*b[-2 if transpose else -1] > 2**30):
        raise ValueError("Unexpected batched matmul dimensions")
    def operand(shape, stride):
        t = torch.empty_strided(shape, stride, dtype=torch.bfloat16, device=probe.DEVICE)
        t.zero_()
        return t.requires_grad_()
    probe.case(f"product.{i}", lambda x, y: x @ (y.transpose(-1, -2) if transpose else y),
               operand(a, sa), operand(b, sb))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("spec", type=Path)
    args = parser.parse_args()
    probe.DEVICE = torch.device("npu", args.device)
    torch.npu.set_device(probe.DEVICE)
    probe.marker("env", hardware=torch.npu.get_device_name(probe.DEVICE), torch=torch.__version__,
                 torch_npu=probe.npu.__version__, hf32=torch.npu.matmul.allow_hf32)
    for i, spec in enumerate(json.loads(args.spec.read_bytes())):
        product(i, spec)
    probe.marker("done")
