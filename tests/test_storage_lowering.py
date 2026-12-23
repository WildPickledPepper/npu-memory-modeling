import ast
import json
import re

import pytest

from mempred import ModelGraphSpec, TrainingPlan, extract_facts, prepare_candidate, prepare_prediction_context, predict_rank
from mempred.ast_graph import graph_from_source
from mempred.engine import _simulate_events
from mempred.graph import MemoryGraph
from mempred.ops import GraphExecContext, TensorState, emit_forward
from mempred.tiled import TileSchedule, inspect_rotation, vocab_contract


PLAN = TrainingPlan(framework_profile="pytorch_2.x_single", sharding_strategy="none")


def lower(tmp_path, body, helpers="", shape=(2, 7, 4)):
    path = tmp_path / "network.py"
    path.write_text("import torch\nraise AssertionError('must not execute')\n" + helpers +
                    "\nclass Network(torch.nn.Module):\n    def __init__(self):\n        super().__init__()\n"
                    "    def forward(self, x):\n" + "".join("        " + s + "\n" for s in body.splitlines()))
    return graph_from_source(path, dict(weight_dtype="bf16", inputs=dict(
        x=dict(shape=list(shape), dtype="bf16", requires_grad=True))))


def forward(graph):
    ctx = GraphExecContext(MemoryGraph(), graph.manifest, PLAN)
    ctx.tensors["x"] = TensorState(ctx.g.temp("x", 112), graph.inputs[0].shape, "bf16")
    for node in graph.blocks[0].ops:
        emit_forward(ctx, node, module="model")
    return ctx


def test_recursive_helpers_guard_range_split_and_reverse(tmp_path):
    graph = lower(tmp_path, """parts = []
for part in torch.split(x, 3, dim=1):
    parts.append(repeat(part, enabled=True))
y = torch.cat(parts, dim=1)
return y.square().mean()""", """
def repeat(t, enabled=False):
    if not enabled:
        return t
    for j in range(2):
        t = gate(t)
    return t
def gate(t):
    return t * torch.sigmoid(t)
""")
    ops = graph.blocks[0].ops
    assert sum(n.op == "mul" for n in ops) == 6
    ctx = forward(graph)
    parts = [ctx.tensors[k] for k in ops[0].outputs]
    assert [t.storage_offset for t in parts] == [0, 12, 24]
    assert [t.shape[1] for t in parts] == [3, 3, 1]
    assert all(t.block_id == ctx.tensors["x"].block_id for t in parts)
    events = _simulate_events(graph, PLAN, None, {})[2].rows
    assert [e["alloc_bytes"] for e in events if e["op"].endswith("backward.cat")] == [112, 112]
    with pytest.raises(ValueError, match="needs review"):
        lower(tmp_path, "return cycle(x)", "def cycle(x):\n    return cycle(x)\n")


def test_views_preserve_storage_and_reject_impossible_view(tmp_path):
    graph = lower(tmp_path, """t = x.transpose(0, 1)
a = t.transpose(0, 1).contiguous()
b = t.reshape(-1)
return b.clone()""")
    ctx = forward(graph)
    t, back, same, copied, cloned = [ctx.tensors[n.outputs[0]] for n in graph.blocks[0].ops]
    assert t.stride == (4, 28, 1)
    assert back.block_id == same.block_id == ctx.tensors["x"].block_id
    assert len({copied.block_id, cloned.block_id, same.block_id}) == 3
    with pytest.raises(ValueError, match="view would require"):
        forward(lower(tmp_path, "return x.transpose(0, 1).view(-1)"))


@pytest.mark.parametrize("call", ["torch.split(x, [1, 2, 1], dim=-1)", "x.split((1, 2, 1), -1)"])
def test_split_sections_alias_and_single_reverse_concat(tmp_path, call):
    graph = lower(tmp_path, f"a, b, c = {call}\nreturn (a * c).square().mean()")
    ctx = forward(graph)
    views = [ctx.tensors[k] for k in graph.blocks[0].ops[0].outputs]
    assert [v.storage_offset for v in views] == [0, 1, 3]
    assert all(v.block_id == ctx.tensors["x"].block_id for v in views)
    rows = _simulate_events(graph, PLAN, None, {})[2].rows
    assert [r["alloc_bytes"] for r in rows if r["op"].endswith(".backward.cat")] == [112, 112]
    assert [r["alloc_bytes"] for r in rows if r["op"].endswith(".zero.1")] == [56, 56]
    with pytest.raises(ValueError, match="split extent"):
        forward(lower(tmp_path, "a, b = x.split((1, 2), -1)\nreturn a.square()"))


def test_inplace_update_checks_saved_alias(tmp_path):
    graph = lower(tmp_path, "y = x.clone()\ny.add_(x)\nreturn y.sigmoid()")
    ctx = forward(graph)
    a, b, _ = graph.blocks[0].ops
    assert ctx.tensors[a.outputs[0]].block_id == ctx.tensors[b.outputs[0]].block_id
    with pytest.raises(ValueError, match="saved storage"):
        forward(lower(tmp_path, "y = x.clone()\nz = y.square()\ny.add_(x)\nreturn z + y"))


KERNEL = """BUFFER_COUNT = 2
def _tile_ranges(V, vt):
    return [(j,min(j+vt,V)) for j in range(0,V,vt)]
class Streaming:
    def forward(ctx, hidden, weight, labels, vt):
        V = weight.shape[0]
        tiles = _tile_ranges(V, vt)
        slots = [torch.empty(N, vt, dtype=hidden.dtype, device=device) for j in range(BUFFER_COUNT)]
        for i, (a,b) in enumerate(tiles):
            stream.wait_event(done[i-BUFFER_COUNT])
            if b-a == vt:
                torch.mm(hidden, weight[a:b].t(), out=slots[i % BUFFER_COUNT])
            else:
                slots[i % BUFFER_COUNT] = hidden @ weight[a:b].t()
        ctx.save_for_backward(hidden, weight, labels, lse, logits)
    def backward(ctx, grad_output):
        V = weight.shape[0]
        tiles = _tile_ranges(V, vt)
        grad_hidden = torch.zeros(N, D, dtype=torch.float32, device=device)
        slots = [torch.empty(N, vt, dtype=hidden.dtype, device=device) for j in range(BUFFER_COUNT)]
        for i, (a,b) in enumerate(tiles):
            stream.wait_event(done[i+1-BUFFER_COUNT])
            slots[(i+1) % BUFFER_COUNT] = hidden @ weight[a:b].t()
        grad_weight = grad_weight * grad_output
"""


def test_source_rotation_and_unsupported_schedules():
    tree = ast.parse(KERNEL)
    assert inspect_rotation(tree.body[-1].body[0], {"BUFFER_COUNT": 2})["buffers"] == 2
    assert vocab_contract(tree)["axis"] == "vocab"
    renamed = KERNEL
    for var in ("hidden", "weight", "slots", "BUFFER_COUNT", "V", "vt", "i", "N", "_tile_ranges"):
        renamed = re.sub(rf"\b{var}\b", "other_" + var, renamed)
    assert vocab_contract(ast.parse(renamed)) == vocab_contract(tree)
    for old, new in [("out=slots[i % BUFFER_COUNT]", "out=slots[0]"), ("wait_event", "unrelated"),
                     ("range(0,V,vt)", "range(0,N,vt)")]:
        assert vocab_contract(ast.parse(KERNEL.replace(old, new))) is None
    schedule = TileSchedule(11, 4, 2)
    assert [schedule.slot(i) for i in range(schedule.count)] == [0, 1, 0]
    assert schedule.tail == 3


def test_fixed_ring_allocation_does_not_scale_with_iterations():
    for extent, expected in ((2, 3 * 8 + 2), (24, 3 * 8), (80000, 3 * 8)):
        memory = MemoryGraph()
        ctx = GraphExecContext(memory, ModelGraphSpec.from_dict(
            dict(manifest=dict(name="tiny", parameters=[]), inputs=[], blocks=[])).manifest, PLAN)
        schedule = TileSchedule(extent, 8, 3)
        slots = schedule.allocate(ctx, "buffer", "stage", 5, "bf16", [])
        memory.emit("consume", inputs=slots)
        assert len(slots) == 3
        assert len(memory.events) <= 3
        assert max(row["peak_bytes"] for row in memory.sweep().rows) == 5 * 2 * expected


@pytest.fixture
def source_loss_context(tmp_path):
    (tmp_path / "chunkloss_cce_kernels.py").write_text(KERNEL)
    (tmp_path / "train.json").write_text(json.dumps(dict(enable_chunk_loss=True, torch_npu="test",
        chunkloss_plan=dict(impl_type="cce", vocab_tile_size=4))))
    facts = extract_facts(tmp_path, config="train.json", sources=["chunkloss_cce_kernels.py"])
    graph = ModelGraphSpec.from_dict(dict(
        dims={"B": 2, "S": 3}, manifest=dict(name="tiny", parameters=[
            dict(name="weight", module_group="head", shape=[11, 8])]),
        inputs=[dict(name="x", shape=[2, 3, 8], requires_grad=True),
                dict(name="y", dtype="int64", shape=[2, 3])],
        blocks=[dict(name="head", wrap_unit="head", inputs=["x"], outputs=["z"], ops=[
            dict(op="linear", id="head", inputs=["x"], params=["weight"], outputs=["z"])]),
            dict(name="loss", inputs=["z", "y"], outputs=["l"], is_loss_block=True,
                 ops=[dict(op="cross_entropy", id="ce", inputs=["z", "y"], outputs=["l"], phase="loss")])]))
    return graph, prepare_prediction_context(graph, PLAN, facts=facts, evidence_root=tmp_path)


def test_candidate_loss_binding_and_ring_release(tmp_path, source_loss_context):
    graph, ctx = source_loss_context
    point = prepare_candidate(ctx, rank=0)
    assert point.graph.blocks[-1].ops[0].attrs["tile_schedule"]["buffers"] == 2
    result = predict_rank(point, sensitivity=False)
    assert result.event_table == predict_rank(ctx, {}, rank=0, sensitivity=False).event_table
    events = {r["op"]: r for r in result.event_table if r["step"] == 2}
    assert events["ce.forward.slots"]["alloc_bytes"] == 2*6*4*2
    assert events["ce.backward.tail"]["alloc_bytes"] == 6*3*2
    assert events["ce.scale_dw"]["by_category_bytes"]["full_grad"] == 2*11*8*2
    assert events["ce.scale_dw"]["free_bytes"] >= 11*8*2 + 2*6*4*2 + 6*3*2
    assert "tile_schedule" not in prepare_candidate(ctx, {"loss_tile_tokens": 2}, rank=0).graph.blocks[-1].ops[0].attrs
    assert graph.blocks[-1].ops[0].op == "cross_entropy"
    with pytest.raises(ValueError, match="changed"):
        (tmp_path / "chunkloss_cce_kernels.py").write_text(KERNEL.replace("COUNT = 2", "COUNT = 3"))
        predict_rank(point)


def test_search_preserves_original_vocab_schedule_and_replay(tmp_path, source_loss_context):
    from mempred import predict, search_configurations
    from mempred.search_inputs import export_solutions
    _, ctx = source_loss_context
    ref = predict(ctx)
    initial = search_configurations(ctx, space="auto", budget=1)
    first = initial["best"]
    assert first["loss_mode"] == "vocabulary" and "loss_tile_tokens" not in first["choice"]
    assert first["rank_peaks_bytes"] == ref["rank_peaks"]
    resumed = search_configurations(ctx, space="auto", budget=4, resume_from=json.loads(json.dumps(initial)))
    assert resumed["history"] == search_configurations(ctx, space="auto", budget=4)["history"]
    assert resumed["reused"] == 1 and resumed["complete"]
    assert {r["loss_mode"] for r in resumed["history"]} == {"vocabulary", "input_graph", "tokens"}
    for row in resumed["history"]:
        assert row["peak_bytes"] == predict(ctx, row["choice"])["peak_bytes"]
        if row["loss_mode"] == "vocabulary":
            assert row["source_events"]["0"]["tile_schedule"]["tile_vocab"] == 4
            assert "tile_projection_replays" not in row["cost_proxy"]
    assert resumed["best"]["peak_bytes"] == ref["peak_bytes"]
    export_solutions(resumed, tmp_path / "plans")
    folder = tmp_path / "plans/minimum"
    assert json.loads((folder / "choice.json").read_bytes()) == {}
    assert json.loads((folder / "resolved_config.json").read_bytes())["tile_schedule"]["buffers"] == 2
    assert search_configurations(ctx, space={"loss_tile_tokens": [0]})["best"]["loss_mode"] == "input_graph"
    limited = search_configurations(ctx, space="auto", capabilities={"loss_tile_tokens": [64]})
    assert limited["best"]["choice"]["loss_tile_tokens"] == 64


def test_loss_schedule_is_local_to_target_framework(tmp_path, source_loss_context):
    from mempred import search_configurations
    graph, ctx = source_loss_context
    plain = search_configurations(graph, PLAN, space="auto", capabilities={"loss_tile_tokens": ["source"]})
    assert plain["best"]["loss_mode"] == "input_graph" and "loss_tile_tokens" not in plain["best"]["choice"]
    report = search_configurations(graph, cards=2, space="auto", budget=2, prune=False,
                                   capabilities={"framework": ["pytorch", "mindspeed"]},
                                   evidence_root=tmp_path, framework_sources={"mindspeed": ctx.facts})
    assert {r["framework"]: r["loss_mode"] for r in report["history"] if "peak_bytes" in r} == {
        "pytorch": "input_graph", "mindspeed": "vocabulary"}
    missing = extract_facts(tmp_path, config="train.json")
    partial = search_configurations(graph, PLAN, facts=missing, evidence_root=tmp_path, space="auto",
                                    stop_on_unresolved=True)
    assert partial["stop_reason"] == "unresolved_pause"
    assert "loss_tile_tokens" not in partial["history"][0]["choice"]
    assert partial["best"] is None and "chunked loss kernel" in partial["history"][0]["unresolved"]
