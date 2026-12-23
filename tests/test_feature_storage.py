import ast

import pytest

from mempred import ModelGraphSpec, TrainingPlan
from mempred.engine import _simulate_events
from mempred.graph import MemoryGraph
from mempred.grouped_decoder import contracts
from mempred.ir import OpNode
from mempred.ngram import local_rows
from mempred.ops import GraphExecContext, TensorState, emit_backward, emit_forward
from mempred.review_checks import _order_findings


def context():
    spec = ModelGraphSpec.from_dict({"manifest": {"name": "test", "parameters": []}})
    return GraphExecContext(MemoryGraph(), spec.manifest, TrainingPlan())


def put(ctx, key, shape, dtype="bf16", grad=True):
    bid = ctx.g.temp(key, ctx.nbytes(shape, dtype), shape=shape, dtype=dtype)
    ctx.tensors[key] = TensorState(bid, shape, dtype, grad)
    return bid


def test_hashed_rows_preserve_history_offset_and_partition():
    ctx = context()
    put(ctx, "ids", (2, 5), "int64", False)
    node = OpNode("hash", "ngram_ids", ("ids",), ("rows",), attrs=dict(order=3, heads=4))
    emit_forward(ctx, node, module="test")
    t = ctx.tensors["rows"]
    assert t.shape == (2, 5, 8) and t.stride == (56, 8, 1) and t.storage_offset == 16
    assert ctx.g.blocks[t.block_id].nbytes == 2 * 7 * 8 * 8
    layout = dict(patterns=["net.layers.{*}.table"], size=4)
    assert local_rows("net.layers.10.table.weight", 100, layout) == 25
    with pytest.raises(ValueError, match="uneven"):
        local_rows("net.layers.10.table.weight", 101, layout)
    with pytest.raises(ValueError, match="outside"):
        local_rows("net.other.10.table.weight", 100, layout)


def test_masked_scatter_retains_only_mask_and_emits_both_gradients():
    ctx = context()
    put(ctx, "text", (2, 7, 8))
    put(ctx, "features", (3, 8))
    mask = put(ctx, "mask", (2, 7, 1), "bool", False)
    node = OpNode("scatter", "masked_scatter", ("text", "mask", "features"), ("out",))
    state = emit_forward(ctx, node, module="test")
    assert state.saved_ids == [mask]
    ctx.grads["out"] = ctx.g.temp("dy", 224)
    emit_backward(ctx, state, module="test")
    assert {k: ctx.g.blocks[v].nbytes for k, v in ctx.grads.items()} == {"text": 224, "features": 48}
    put(ctx, "features", (3, 7))
    with pytest.raises(ValueError, match="masked feature"):
        emit_forward(ctx, node, module="test")


@pytest.mark.parametrize("offload", [True, False])
def test_checkpoint_cannot_release_embedding_indices_held_by_an_earlier_backward(offload):
    graph = ModelGraphSpec.from_dict(dict(
        manifest=dict(name="net", parameters=[dict(name="emb.weight", module_group="emb", shape=[16, 4])]),
        inputs=[dict(name="ids", shape=[2, 3], dtype="int64")],
        blocks=[
            dict(name="emb", inputs=["ids"], outputs=["x"], ops=[
                dict(id="emb", op="embedding", inputs=["ids"], outputs=["x"], params=["emb.weight"])]),
            dict(name="reuse", checkpoint=True, inputs=["x", "ids"], outputs=["z"], ops=[
                dict(id="gate", op="scalar_pointwise", inputs=["x", "ids"], outputs=["z"])]),
            dict(name="loss", inputs=["z"], outputs=["loss"], is_loss_block=True, ops=[
                dict(id="loss", op="square_mean_loss", inputs=["z"], outputs=["loss"])])]))
    plan = TrainingPlan(framework_profile="pytorch_2.x_single", sharding_strategy="none",
                        activation_offload=offload)
    memory = _simulate_events(graph, plan, None, {})[0]
    ids = [b for b in memory.blocks if b.name == "ids"]
    assert ids and all(memory.events[b.last_event].op == "emb.backward" for b in ids)
    assert sum(e.op == "act_offload.d2h.reuse" for e in memory.events) == (len(ids) if offload else 0)


def test_ambiguous_constructor_does_not_suppress_order_findings():
    graph = ModelGraphSpec.from_dict(dict(
        manifest=dict(name="net", parameters=[dict(name="net.branch."+k+".weight", module_group=k,
                                                   shape=[2, 2]) for k in ("left", "right")]),
        blocks=[dict(name="block", ops=[dict(id=k, op="linear", params=["net.branch."+k+".weight"])
                                       for k in ("right", "left")])]))
    text = """
class Active:
    pass
class Inactive:
    def forward(self, x):
        return self.right(self.left(x))
class Model:
    def __init__(self):
        self.branch = Active()
"""
    assert not list(_order_findings(ast.parse(text), "model", graph))
    assert list(_order_findings(ast.parse(text+"        self.branch = Inactive()\n"), "model", graph))


def test_compressed_layers_never_inherit_uncompressed_sink_program():
    source = ast.parse("""
class Grouped:
    def forward(self, x):
        return torch.bmm(self.n_groups, x)
class Layer:
    def forward(self, x):
        kv = self.kv_norm(self.kv_proj(x))
        grouped = attention(self.q_b_norm(x), kv, s_aux=self.sinks)
        return self.o_b_proj(self.o_a_proj(grouped))
def eager_attention_forward(module, probs, combined_logits):
    sinks = module.sinks.reshape(1)
    return combined_logits.max(1), probs[..., :-1]
""")
    cfg = dict(layer_types=["sliding_attention", "compressed_attention"])
    assert contracts(source, cfg, None, 2)["sliding"] == {0}
    assert not contracts(source, dict(compress_ratios=[0]), None, 1)["sliding"]
