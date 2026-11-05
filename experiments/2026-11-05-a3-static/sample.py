"""Record per-device counters and tensor backing blocks in the upstream training loop."""

from functools import wraps
import json
import os
from pathlib import Path
import platform

import torch
import torch_npu
import transformers
from torch.distributed.tensor import DTensor

from train_fsdp2 import AutoTrainer


def record_tensors(model, optimizer):
    blocks = {}

    def add(role, name, tensor):
        if not isinstance(tensor, torch.Tensor):
            return
        local = tensor.to_local() if isinstance(tensor, DTensor) else tensor
        storage = local.untyped_storage()
        size = storage.nbytes()
        if size == 0:
            return
        key = f"{local.device}/{storage.data_ptr()}"
        block = blocks.setdefault(key, {"device": str(local.device), "bytes": size, "refs": []})
        block["refs"].append({
            "role": role, "name": name, "dtype": str(local.dtype),
            "local_shape": list(local.shape), "logical_shape": list(tensor.shape),
            "offset_elements": local.storage_offset(), "view_bytes": local.numel() * local.element_size(),
            "mesh_dims": list(tensor.device_mesh.mesh_dim_names or ()) if isinstance(tensor, DTensor) else None,
            "placements": [str(value) for value in tensor.placements] if isinstance(tensor, DTensor) else None,
        })

    param_names = {}
    for name, param in model.named_parameters(remove_duplicate=False):
        param_names.setdefault(id(param), name)
        add("parameter", name, param)
        add("gradient", name, param.grad)
    for name, buffer in model.named_buffers(remove_duplicate=False):
        add("module_buffer", name, buffer)
    optimizers = getattr(optimizer, "optimizers_dict", {"adamw": optimizer})
    for opt_name, opt in optimizers.items():
        for group_index, group in enumerate(opt.param_groups):
            for index, param in enumerate(group["params"]):
                name = param_names.get(id(param), f"{opt_name}/{group_index}/{index}")
                add("optimizer_parameter", name, param)
                for state_name, value in opt.state.get(param, {}).items():
                    add("optimizer_state", f"{name}/{state_name}", value)
    return blocks


def attach(trainer, out):
    rank = torch.distributed.get_rank()
    device = torch.npu.current_device()
    counters = out / f"rank-{rank:02d}.jsonl"
    with counters.open("x", encoding="utf-8") as file:
        file.write(json.dumps({
            "event": "environment", "rank": rank, "local_rank": int(os.environ["LOCAL_RANK"]),
            "device_index": device, "world_size": torch.distributed.get_world_size(),
            "device_name": torch.npu.get_device_name(device), "host": platform.node(),
            "torch": torch.__version__, "torch_npu": torch_npu.__version__,
            "transformers": transformers.__version__, "python": platform.python_version(),
            "optimizer": type(trainer.optimizer).__name__,
        }) + "\n")

    def capture(phase):
        step = trainer.global_step + 1
        if step not in (6, 7, 8):
            return
        torch.npu.synchronize(device)
        if phase == "before_forward":
            torch.npu.reset_peak_memory_stats(device)
        row = {
            "event": "sample", "step": step, "phase": phase, "rank": rank,
            "allocated_bytes": torch.npu.memory_allocated(device),
            "reserved_bytes": torch.npu.memory_reserved(device),
            "peak_allocated_so_far_bytes": torch.npu.max_memory_allocated(device),
            "blocks": record_tensors(trainer.model, trainer.optimizer),
        }
        with counters.open("a", encoding="utf-8") as file:
            file.write(json.dumps(row, separators=(",", ":")) + "\n")

    def around(method, *, before=None, after=None):
        @wraps(method)
        def wrapped(*args, **kwargs):
            if before:
                capture(before)
            result = method(*args, **kwargs)
            if after:
                capture(after)
            return result
        return wrapped

    trainer.training_step = around(trainer.training_step, before="before_forward", after="after_backward")
    trainer.optimizer.step = around(trainer.optimizer.step, after="after_optimizer")
    trainer.optimizer.zero_grad = around(trainer.optimizer.zero_grad, after="after_zero_grad")


def main():
    if not torch.npu.is_available() or torch.npu.device_count() != 16:
        raise RuntimeError("Expected exactly 16 visible logical NPUs. Check npu-smi and ASCEND_RT_VISIBLE_DEVICES.")
    job = AutoTrainer()
    if os.environ["A3_PROFILE_ONLY"] != "1":
        attach(job.trainer.trainer, Path(os.environ["A3_SAMPLE_DIR"]))
    job.train()


if __name__ == "__main__":
    main()
