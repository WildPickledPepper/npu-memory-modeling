"""Check allocation boundaries and negative cases for the expanded offline model."""
from dataclasses import replace
import json
from pathlib import Path
import runpy

import pytest

from mempred import ModelGraphBuilder, TrainingPlan, run_prediction, search_configurations
from mempred.engine import _simulate_events
from mempred.matmul_workspace import lookup_linear, plateau_index
from mempred.workspace_contracts import VERSION
from mempred.workspace_model import TARGET

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT/"evidence/2026-12-25-workspace-contracts"
TOOLS = ROOT/"experiments/2026-12-25-workspace-contracts"
BACKEND = dict(TARGET, workspace_model=VERSION)
PLAN = TrainingPlan(framework_profile="pytorch_2.x_single", sharding_strategy="none", backend=BACKEND)


def test_verified_population_and_replay():
    counts, held = runpy.run_path(str(TOOLS/"check.py"))["check"](EVIDENCE)
    assert counts["conditional"] > 0 and counts["exact"] > 0
    assert held["equal"] > 0 and held["different"] == 0
    build = runpy.run_path(str(TOOLS/"recover.py"))["profile"]
    profile = build(json.loads((EVIDENCE/"bias.json").read_bytes()))
    assert profile == json.loads((EVIDENCE/"profile.json").read_bytes())
    replace(PLAN, backend=profile)
    with pytest.raises(ValueError):
        replace(PLAN, backend=dict(BACKEND, torch_npu="other"))


def test_interpolation_stays_inside_equal_neighbors():
    env = dict(TARGET, arch="DAV_2201")
    sig = dict(env, op="linear", phase="forward", params=[[256, 128]], inputs=[[1, 64, 128]],
               layout="ND", input_dtypes=["bf16"], dtype="bf16")
    cache = dict(environment=env, queries={"bf16 0 2 256 128 1 32 128": 512,
                                              "bf16 0 2 256 128 1 128 128": 512})
    assert lookup_linear(sig, cache) is None
    index = plateau_index(cache)
    assert lookup_linear(sig, cache, index=index)["estimated"] is True
    for shape in ([2, 64, 128], [1, 256, 128], [1, 63, 128]):
        assert lookup_linear(dict(sig, inputs=[shape]), cache, index=index) is None
    cache["queries"]["bf16 0 2 256 128 1 128 128"] = 1024
    assert lookup_linear(sig, cache, index=plateau_index(cache)) is None


def test_slice_does_not_consume_prior_allocations():
    b = ModelGraphBuilder("offset")
    x = b.add_input("x", (32, 128), requires_grad=True)
    with b.block("body", inputs=(x,)):
        a = b.op("relu", inputs=(x,))
        y = b.op("slice", inputs=(a,), attrs={"start": 0, "end": 64, "dim": -1, "scatter_backward": True})
    with b.block("loss", inputs=(y,), is_loss_block=True):
        b.square_mean_loss(y)
    r = run_prediction(b.build(), PLAN, quick=True)
    calls = r.framework_profile["audit"]["workspace_coverage"]["operators"]
    assert {r["status"] for r in calls if r["op"] == "slice" and r["phase"] == "forward"} == {
        "alias_or_no_allocation"}


def test_unidentified_scalar_is_not_rotary_and_replay_is_offline(monkeypatch):
    def reject(*a, **kw):
        raise AssertionError("No device probe in prediction or search")
    monkeypatch.setattr("subprocess.run", reject)
    b = ModelGraphBuilder("opaque")
    x = b.add_input("x", (2, 4, 96, 64), requires_grad=True)
    with b.block("body", inputs=(x,), checkpoint=True):
        y = b.op("scalar_pointwise", inputs=(x,), id="unrelated.q_rotary")
        y = b.op("scalar_pointwise", inputs=(y,), id="arbitrary", attrs={"workspace_path": "rotary"})
    with b.block("loss", inputs=(y,), is_loss_block=True):
        b.square_mean_loss(y)
    graph = b.build()
    r = run_prediction(graph, PLAN, quick=True)
    events = {e["op"] for e in r.event_table}
    assert {"arbitrary.rotate_half", "recompute.arbitrary.rotate_half",
            "arbitrary.backward.rotate_half"} <= events
    assert "unrelated.q_rotary.rotate_half" not in events
    assert "scalar_pointwise.forward" in r.framework_profile["audit"]["unmatched_operator_phases"]
    assert search_configurations(graph, PLAN, space={})["best"]["peak_bytes"] == max(
        e["peak_bytes"] for e in r.event_table)


def test_broadcast_and_normalization_have_local_scratch():
    b = ModelGraphBuilder("composite")
    x = b.add_input("x", (1, 64, 256), requires_grad=True)
    w = b.add_param("w", "net", (256,))
    gain = b.add_input("gain", (1, 64, 1), requires_grad=True)
    with b.block("net", inputs=(x, gain), wrap_unit="net"):
        y = b.rmsnorm(x, w, id="norm")
        y = b.op("mul", inputs=(y, gain), id="product")
    with b.block("loss", inputs=(y,), is_loss_block=True):
        b.square_mean_loss(y)
    g, _, _ = _simulate_events(b.build(), PLAN, None, BACKEND)
    events = {g.events[s.born_event].op: s for s in g.blocks if s.category == "workspace"}
    assert events["product.sum_to_size.1"].nbytes == 1024
    assert events["norm.square"].nbytes == 1536 and events["norm.rstd"].nbytes == 1024
    assert all(b.born_event == b.last_event for b in events.values())


def test_partial_rotary_and_uncached_softmax_cast():
    b = ModelGraphBuilder("partial")
    x = b.add_input("x", (1, 4, 16, 96), requires_grad=True)
    with b.block("unit", inputs=(x,)):
        y = b.op("scalar_pointwise", inputs=(x,), id="rope", attrs={"workspace_path": "rotary", "rotary_dim": 32})
        y = b.op("softmax", inputs=(y,), id="probs", attrs={"upcast_dtype": "fp32"})
    with b.block("loss", inputs=(y,), is_loss_block=True):
        b.square_mean_loss(y)
    g, _, _ = _simulate_events(b.build(), PLAN, None, BACKEND)
    sizes = {g.events[s.born_event].op: s.nbytes for s in g.blocks if s.category != "workspace"}
    assert sizes["rope.cos_product"] == sizes["rope.backward.rotate_half"] == 1 * 4 * 16 * 32 * 2
    assert sizes["rope"] == sizes["rope.backward.merge"] == sizes["probs.softmax.cast_backward"] == 1 * 4 * 16 * 96 * 2
    assert any(s.name == "probs.cast_input" and s.nbytes == 1 * 4 * 16 * 96 * 4 for s in g.blocks)


def test_offline_profile_cross_framework_search(monkeypatch):
    def reject(*args, **kwargs):
        raise AssertionError("Search must use only local descriptors")
    monkeypatch.setattr("subprocess.Popen", reject)
    monkeypatch.setattr("socket.socket.connect", reject)
    b = ModelGraphBuilder("workspace")
    w = b.add_param("w", "unit", (256,))
    x = b.add_input("x", (1, 128, 256), requires_grad=True)
    with b.block("unit", inputs=(x,), wrap_unit="unit"):
        y = b.rmsnorm(x, w)
    with b.block("loss", inputs=(y,), is_loss_block=True):
        b.square_mean_loss(y)
    plan = TrainingPlan(framework_profile="pytorch_2.10_fsdp2", world_size=2, fsdp_size=2,
                        backend=json.loads((EVIDENCE/"profile.json").read_bytes()))
    frameworks = ["pytorch", "deepspeed", "mindspeed", "megatron_core", "fsdpturbo"]
    result = search_configurations(b.build(), plan, space={
        "framework": frameworks, "sharding_strategy": ["fsdp2", "zero2", "ddp"],
        "checkpoint": ["all", "none"]}, prune=False)
    assert result["unresolved"] == 0 and result["best"]["peak_bytes"] > 0
    assert {item["choice"]["framework"] for item in result["history"] if item.get("peak_bytes")} == set(frameworks)


def test_tiled_projection_charges_full_and_tail_without_repeated_slot_sum():
    b = ModelGraphBuilder("tiles")
    x = b.add_input("x", (1, 1024, 1024), requires_grad=True)
    labels = b.add_input("labels", (1, 1024), dtype="int64")
    w = b.add_param("w", "head", (3072, 1024))
    with b.block("head", inputs=(x, labels), is_loss_block=True, wrap_unit="head"):
        b.op("chunked_cross_entropy", id="tile", inputs=(x, labels), params=(w,),
             attrs={"tile_schedule": {"axis": "vocab", "buffers": 3, "tile_vocab": 2048}})
    g, _, _ = _simulate_events(b.build(), PLAN, None, BACKEND)
    sites = {g.events[blk.born_event].op for blk in g.blocks
             if blk.category == "workspace" and blk.name.startswith("tile.")}
    assert sites == {"tile.forward.slots", "tile.forward.tail", "tile.backward.slots", "tile.backward.tail"}
