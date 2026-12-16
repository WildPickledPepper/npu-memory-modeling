"""Measure the harness's post-backward tensor storage, independently of mempred."""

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
        self.baseline = {t.untyped_storage()._cdata for p in params for t in (p, p.grad)}
        self.extra = {}
        self.peak = 0
        self.trigger = "none"

    def live_bytes(self):
        return sum(size for ref, size in self.extra.values() if not ref.expired())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        output = func(*args, **(kwargs or {}))
        for tensor in tree_leaves(output):
            if isinstance(tensor, Tensor):
                storage = tensor.untyped_storage()
                if storage._cdata not in self.baseline:
                    self.extra[storage._cdata] = (StorageWeakRef(storage), storage.nbytes())
        now = self.live_bytes()
        if now > self.peak:
            self.peak, self.trigger = now, str(func)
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
            for step in (1, 2):
                x = torch.randn(2, 1024) + rank
                layer(x).square().mean().backward()
                probe = StorageProbe(params)
                with probe:
                    train.post_backward(case, params)
                if probe.live_bytes():
                    raise RuntimeError(f"{case} left live scratch")
                rows.append(dict(case=case, rank=rank, step=step, extra_bytes=probe.peak,
                                 trigger=probe.trigger, device="cpu", torch=torch.__version__))
                opt.step()
                opt.zero_grad(set_to_none=True)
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
