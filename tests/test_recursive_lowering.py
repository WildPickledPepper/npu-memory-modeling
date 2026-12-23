import pytest

from mempred import ModelGraphSpec, TrainingPlan
from mempred.ast_graph import symbolic_graph_from_source
from mempred.engine import _simulate_events


ENTRY = """import torch
from helpers import call as activate
class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        if x.size(1) > 2:
            return activate(x)
        return x.sigmoid()
"""
FUNCTION = """import torch
raise AssertionError('target code must not execute')
class Square(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x * x
    @staticmethod
    def backward(ctx, dy):
        x, = ctx.saved_tensors
        return 2 * x * dy
"""


def build(root, body=FUNCTION, entry=ENTRY, width=3):
    path = root / "net.py"
    path.write_text(entry)
    helper = root / "helpers.py"
    helper.write_text("import ops as local\ndef call(t):\n    return local.Square.apply(t)\n")
    op = root / "ops.py"
    op.write_text(body)
    sig = dict(class_name="Net", weight_dtype="bf16",
               inputs=dict(x=dict(shape=[2, width], dtype="bf16", requires_grad=True)))
    return symbolic_graph_from_source(path, sig, module_sources=[helper, op])


def test_local_imports_static_backward_and_dependency_invalidation(tmp_path):
    entry = ENTRY.replace("return activate(x)", "return activate(x).square().mean()")
    raw = build(tmp_path, entry=entry)
    graph = ModelGraphSpec.from_dict(raw)
    node = graph.blocks[0].ops[0]
    assert node.op == "autograd" and node.attrs["saved"] == ["in0"]
    assert [n["op"] for n in node.attrs["backward"]] == ["scalar_pointwise", "mul"]
    plan = TrainingPlan(framework_profile="pytorch_2.x_single", sharding_strategy="none")
    events = _simulate_events(graph, plan, None, {})[2].rows
    assert [e["alloc_bytes"] for e in events if e["op"].endswith(".backward_1")] == [12, 12]
    assert [e["alloc_bytes"] for e in events if e["op"].endswith(".backward.exit")] == [0, 0]
    updated = build(tmp_path, FUNCTION.replace("x, = ctx.saved_tensors", "x = ctx.saved_tensors[0]"))
    modules = lambda g: [s for s in g["manifest"]["notes"] if s.startswith("module_sha256=")]
    assert len(modules(raw)) == 2 and modules(updated) != modules(raw)


def test_branch_guard_and_loop_extent(tmp_path):
    raw = build(tmp_path, width=2)
    assert raw["blocks"][0]["ops"][0]["op"] == "sigmoid"
    raw["inputs"][0]["shape"][1] = 4
    with pytest.raises(ValueError, match="branch input changed"):
        ModelGraphSpec.from_dict(raw)
    entry = ENTRY.split("        if")[0] + """        b, w = x.shape
        for i in range(w):
            x = x.sigmoid()
        return x
"""
    assert len(build(tmp_path, entry=entry)["blocks"][0]["ops"]) == 3


@pytest.mark.parametrize("body", ["if dy.sum(): return x", "return dy.exp()", "return dy, dy"])
def test_reject_untraceable_backward(tmp_path, body):
    with pytest.raises(ValueError, match="needs review"):
        build(tmp_path, FUNCTION.replace("return 2 * x * dy", body))


def test_reject_alias_and_data_dependent_guards(tmp_path):
    with pytest.raises(ValueError, match="ambiguous import"):
        build(tmp_path, entry="import ops as activate\n" + ENTRY)
    with pytest.raises(ValueError, match="needs review"):
        build(tmp_path, entry=ENTRY.replace("x.size(1)", "x.sum()"))


def test_named_dimension_guard_and_invalid_unpack(tmp_path):
    entry = ENTRY.replace("if x.size(1)", "width = x.shape[-1]\n        if width")
    raw = build(tmp_path, entry=entry)
    assert raw["blocks"][0]["ops"][0]["op"] == "autograd"
    raw["inputs"][0]["shape"][-1] = 1
    with pytest.raises(ValueError, match="branch input changed"):
        ModelGraphSpec.from_dict(raw)
    with pytest.raises(ValueError, match="needs review"):
        build(tmp_path, entry=ENTRY.replace("if x.size(1)", "a, b, c = x.shape\n        if b"))


@pytest.mark.parametrize("width,expected", [(3, "autograd"), (6, "sigmoid")])
def test_dimension_arithmetic_bound_before_branch(tmp_path, width, expected):
    entry = ENTRY.replace("if x.size(1) > 2:", "width = x.shape[-1]\n        odd = width % 2 == 1\n        if odd:")
    raw = build(tmp_path, entry=entry, width=width)
    assert raw["blocks"][0]["ops"][0]["op"] == expected
    raw["inputs"][0]["shape"][-1] += 1
    with pytest.raises(ValueError, match="branch input changed"):
        ModelGraphSpec.from_dict(raw)
    with pytest.raises(ValueError, match="needs review"):
        build(tmp_path, entry=entry.replace("% 2", "% 0"))
