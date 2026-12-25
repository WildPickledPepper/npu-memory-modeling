"""Validate the isolated linear path after recording the ACLNN planning metadata."""
import argparse
import json

import torch
import torch_npu


def sample(m, k, n, device):
    x, w, dy = [torch.zeros(s, dtype=torch.bfloat16, device=device, requires_grad=i < 2)
                for i, s in enumerate(((1, m, k), (n, k), (1, m, n)))]
    for trial in range(2):
        torch.npu.synchronize()
        if trial:
            torch.npu.memory._record_memory_history(enabled="all", context="all", stacks="python",
                                                    max_entries=1024)
        torch.npu.reset_peak_memory_stats()
        start = torch.npu.memory_allocated()
        y = torch.nn.functional.linear(x, w)
        torch.npu.synchronize()
        forward = torch.npu.max_memory_allocated() - start
        torch.npu.reset_peak_memory_stats()
        base = torch.npu.memory_allocated()
        dx, dw = torch.autograd.grad(y, (x, w), dy)
        torch.npu.synchronize()
        backward = torch.npu.max_memory_allocated() - base
        if trial:
            trace = torch.npu.memory._snapshot()["device_traces"][device.index]
            torch.npu.memory._record_memory_history(enabled=None)
            return dict(m=m, k=k, n=n, forward_B=forward, backward_B=backward,
                        dw_stride=list(dw.stride()),
                        allocations_B=[e["size"] for e in trace if e["action"] == "alloc"])
        del dx, dw, y


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, required=True)
    args = parser.parse_args()
    target = torch.device("npu", args.device)
    torch.npu.set_device(target)
    data = dict(hardware=torch.npu.get_device_name(target), torch_npu=torch_npu.__version__,
                torch=torch.__version__, logical_device=args.device, hf32=torch_npu.npu.matmul.allow_hf32)
    data["cases"] = [sample(*dims, target) for dims in (
        (512, 1024, 151936), (256, 2048, 151936), (2048, 1024, 151936),
        (128, 1024, 3072), (512, 1024, 1024), (512, 3072, 1024))]
    print(json.dumps(data))
