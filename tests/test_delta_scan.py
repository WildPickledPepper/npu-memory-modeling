import ast

import pytest

from mempred import ModelGraphSpec, TrainingPlan
from mempred.delta_scan import scan_contract
from mempred.graph import MemoryGraph
from mempred.ir import OpNode
from mempred.ops import GraphExecContext, TensorState, emit_backward, emit_forward


def scan(seq, chunk, kh=1, inference=False):
    graph = ModelGraphSpec.from_dict({"manifest": {"name": "test", "parameters": []}})
    ctx = GraphExecContext(MemoryGraph(), graph.manifest, TrainingPlan(inference_only=inference))
    for key, tail in zip("qkvbg", ((kh, 3), (kh, 3), (2, 5), (2,), (2,))):
        shape = (2, seq, *tail)
        dtype = "fp32" if key == "g" else "bf16"
        ctx.tensors[key] = TensorState(ctx.g.temp(key, ctx.nbytes(shape, dtype)), shape, dtype)
    node = OpNode("delta", "chunk_delta", tuple("qkvbg"), ("out",), attrs={"chunk_size": chunk})
    return ctx, emit_forward(ctx, node, module="test")


@pytest.mark.parametrize("length", [1, 4, 5, 11])
def test_scan_lifetimes_and_reverse_order(length):
    ctx, state = scan(length, 4)
    count = (length + 3) // 4
    saved = {ctx.g.blocks[i].name: ctx.g.blocks[i] for i in state.saved_ids}
    assert ctx.tensors["out"].shape == (2, length, 2, 5)
    assert saved["delta.system"].shape == (2, 2, count, 4, 4)
    assert saved["delta.key.float"].shape == (2, 2, length, 3)
    assert saved["delta.causal"].nbytes == 16
    assert ("delta.scaled_query" in saved) == (count > 1)
    assert f"delta.state.{count}" not in saved
    assert len(saved) == len(state.saved_ids)
    stages = state.extra["stages"]
    assert {k: len(v) for k, v in stages.items() if isinstance(k, str)} == {
        "norm": 4, "pair": 10, "beta": 2, "solve": 3, "scan": 3 + int(count > 1)}
    assert all(len(stages[i]) == 2 for i in range(count))
    ctx.grads["out"] = ctx.g.temp("dy", 2*length*2*5*2)
    emit_backward(ctx, state, module="test")
    assert set(ctx.grads) == set("qkvbg")
    for i in range(count):
        assert ctx.g.events[saved[f"delta.state.{i}"].last_event].op == f"delta.backward.state.{i}"
    assert saved["delta.system"].last_event < saved["delta.key.float"].last_event
    assert [e.op for e in ctx.g.events if e.op.startswith("delta.backward.state.")] == [
        f"delta.backward.state.{i}" for i in reversed(range(count))]


def test_scan_invalid_geometry_and_unselected_branches():
    assert not scan(4, 4, inference=True)[1].saved_ids
    for args in ((4, 0), (5, 2, 3), (5000, 1)):
        with pytest.raises(ValueError, match="chunk count|delta scan"):
            scan(*args)
    for k in ("gdn_implementation", "rmsnormgated_implementation", "causal_conv1d_implementation"):
        assert scan_contract(ast.parse("pass"), {k: "fused"}) is None


def test_no_grad_indexer_group_window_and_tail():
    graph = ModelGraphSpec.from_dict({"manifest": {"name": "test", "parameters": []}})
    ctx = GraphExecContext(MemoryGraph(), graph.manifest, TrainingPlan())
    ctx.tensors["x"] = TensorState(ctx.g.temp("x", 144), (1, 9, 8), "bf16")
    attrs = dict(heads=3, width=4, top=11, group=4, budget=8, method="compressed")
    op = OpNode("index", "index_select_tokens", ("x",), ("idx",), attrs=attrs)
    state = emit_forward(ctx, op, module="test")
    assert not state.saved_ids and not ctx.tensors["idx"].requires_grad
    assert ctx.tensors["idx"].shape == (1, 9, 11)
    assert ctx.tensors["idx"].dtype == "int32"
    scores = next(b for b in ctx.g.blocks if b.name == "index.scores")
    assert scores.shape == (1, 9, 3, 3)
    assert ctx.g.events[scores.last_event].op == "index.relu"
    with pytest.raises(ValueError, match="unfinished tail"):
        emit_forward(ctx, OpNode("invalid", op.op, op.inputs, op.outputs, attrs=dict(attrs, top=8)), module="test")
