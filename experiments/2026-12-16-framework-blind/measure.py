"""Track full-step tensor storage and the post-backward increment independently of mempred."""

import argparse
import ast
import hashlib
import json
from collections import OrderedDict
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch._utils import _flatten_dense_tensors, _take_tensors, _unflatten_dense_tensors
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

import train


COMPONENTS = {
    "horovod.py": ("ca17354d7b06b735b45dedd27b42761f240c79a7f2c1e6a33e58ed7717ce843d",
                   {"Compressor", "NoneCompressor", "FP16Compressor", "Compression"}),
    "mmcv.py": ("f5a3f4dbf88cce6a417eb0b9ab76e25a93a03f98f2563fa886195b4754748fb9",
                {"get_dist_info", "allreduce_grads", "_allreduce_coalesced"}),
    "fairscale.py": ("a66bc62321311aa0fa0ef0b306253d77da607d1a1a5faada56dde7e57791bd20",
                     {"FlatParameter"}),
}


def load_components(root):
    # Keep the original function/class bodies, without importing unrelated package code.
    namespace = dict(globals())
    for name, (expected, names) in COMPONENTS.items():
        data = (root / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Unexpected source digest: {name}")
        tree = ast.parse(data)
        tree.body = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))
                     and node.name in names]
        if {node.name for node in tree.body} != names:
            raise ValueError(f"Missing definitions: {name}")
        exec(compile(tree, name, "exec"), namespace)
    for name in ("Compression", "allreduce_grads", "FlatParameter", "dist"):
        setattr(train, name, namespace[name])


class StorageProbe(TorchDispatchMode):
    def __init__(self, params):
        super().__init__()
        self.storages = {}
        self.track(params, "parameter")

    def track(self, tensors, op):
        for tensor in tree_leaves(tensors):
            if isinstance(tensor, Tensor):
                storage = tensor.untyped_storage()
                self.storages.setdefault(storage._cdata, (StorageWeakRef(storage), storage.nbytes(), op))

    def begin_step(self):
        self.stage = "input"
        self.step_peak = self.live_bytes()
        self.step_trigger = self.peak_stage = "entry"
        self.peak_live = self.live_blocks()
        self.stage_peaks = {}
        self.peak, self.trigger = 0, "none"

    def live_blocks(self):
        return [(op, size) for ref, size, op in self.storages.values() if not ref.expired()]

    def live_bytes(self):
        return sum(size for _, size in self.live_blocks())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        output = func(*args, **(kwargs or {}))
        self.track(output, str(func))
        now = self.live_bytes()
        self.stage_peaks[self.stage] = max(self.stage_peaks.get(self.stage, 0), now)
        if now > self.step_peak:
            self.step_peak, self.step_trigger, self.peak_stage = now, str(func), self.stage
            self.peak_live = self.live_blocks()
        if self.stage == "post_backward" and now - self.entry > self.peak:
            self.peak, self.trigger = now - self.entry, str(func)
        return output


def worker(rank, root, rendezvous, out):
    torch.set_num_threads(1)
    torch.manual_seed(123)
    load_components(root)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=40))
    rows = []
    try:
        for case in ("h16", "h0", "mc", "mi", "fv", "fc"):
            layer = nn.Linear(1024, 512)
            params = list(layer.parameters())
            opt = torch.optim.SGD(params, lr=0.001, foreach=False)
            probe = StorageProbe(params)
            for step in (1, 2):
                probe.begin_step()
                with probe:
                    x = torch.randn(2, 1024) + rank
                    probe.stage = "forward"
                    loss = layer(x).square().mean()
                    probe.stage = "backward"
                    loss.backward()
                    del loss
                    probe.stage = "post_backward"
                    probe.entry = probe.live_bytes()
                    train.post_backward(case, params)
                    if probe.live_bytes() != probe.entry:
                        raise RuntimeError(f"{case} left live scratch")
                    probe.stage = "optimizer"
                    opt.step()
                    probe.stage = "zero_grad"
                    probe.stage_peaks["zero_grad"] = probe.live_bytes()
                    opt.zero_grad(set_to_none=True)
                if probe.live_bytes() != sum(t.untyped_storage().nbytes() for t in (*params, x)):
                    raise RuntimeError(f"{case}: unexpected live storage after zero_grad")
                rows.append(dict(case=case, rank=rank, step=step, extra_bytes=probe.peak,
                                 trigger=probe.trigger, device="cpu", torch=torch.__version__,
                                 step_peak_bytes=probe.step_peak, step_trigger=probe.step_trigger,
                                 peak_stage=probe.peak_stage, stage_peaks=probe.stage_peaks,
                                 peak_live=probe.peak_live, post_backward_entry=probe.entry))
            del x
    finally:
        dist.destroy_process_group()
    (out / f"cpu-{rank}.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        uri = (Path(tmp) / "group").as_uri()
        torch.multiprocessing.spawn(worker, (args.sources, uri, args.out), nprocs=2)
