"""Independent PyTorch storage checks on synthetic tensors, never on the target trainer."""
from contextlib import nullcontext
from itertools import permutations
from pathlib import Path
import sys

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from mempred import ModelGraphSpec, TrainingPlan
from mempred.graph import MemoryGraph
from mempred.ir import OpNode
from mempred.ops import GraphExecContext, TensorState, emit_forward
from mempred.tensor_layout import contiguous, preserved_strides, reshape_strides


def check(mode):
    count = 0
    with FakeTensorMode() if mode == "fake" else nullcontext():
        for shape in ((2, 3, 4), (1, 6, 4), (2, 1, 3, 4)):
            x = torch.empty(shape, device="meta" if mode == "meta" else "cpu")
            views = [x.permute(dims) for dims in permutations(range(len(shape)))]
            views.extend((x[..., 1:], x[..., ::2], x[..., :1].expand_as(x)))
            for t in views:
                sizes, strides = tuple(t.shape), t.stride()
                assert contiguous(sizes, strides) == t.is_contiguous()
                assert preserved_strides(sizes, strides) == t.clone().stride()
                for target in [(t.numel(),), (1, t.numel()), (t.numel() // 2, 2), sizes]:
                    actual = t.reshape(target)
                    expected = reshape_strides(sizes, strides, target)
                    alias = torch._C._is_alias_of(t, actual)
                    assert alias == (expected is not None), (mode, sizes, strides, target)
                    if alias:
                        assert all(n == 1 or a == b for n, a, b in zip(target, actual.stride(), expected))
                    count += 1
    print(mode, count, "reshape and alias checks")


def saved_check():
    graph = ModelGraphSpec.from_dict(dict(manifest=dict(name="toy", parameters=[]), inputs=[], blocks=[]))
    ctx = GraphExecContext(MemoryGraph(), graph.manifest, TrainingPlan())
    for left, right in ((True, False), (False, True), (True, True)):
        x = torch.randn(2, 4, requires_grad=left)
        y = torch.randn(2, 4, requires_grad=right)
        ids = {}
        for name, tensor in (("x", x), ("y", y)):
            bid = ctx.g.temp(name, tensor.numel() * tensor.element_size())
            ids[tensor.data_ptr()] = bid
            ctx.tensors[name] = TensorState(bid, tuple(tensor.shape), "fp32", tensor.requires_grad)
        saved = []

        def pack(tensor):
            saved.append(ids[tensor.data_ptr()])
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            (x * y).sum().backward()
        state = emit_forward(ctx, OpNode("product", "mul", ("x", "y"), ("z",)), module="toy")
        assert sorted(state.saved_ids) == sorted(saved)
    print("autograd", 3, "saved tensor checks")


if __name__ == "__main__":
    print(torch.__version__)
    for kind in ("cpu", "meta", "fake"):
        check(kind)
    saved_check()
