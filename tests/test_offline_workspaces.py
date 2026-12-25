"""Offline-only tests for unseen shapes, execution stages and environment guards."""
from dataclasses import replace
import csv
import json
from pathlib import Path
import runpy

import pytest

from mempred import ModelGraphBuilder, TrainingPlan, run_prediction, search_configurations
from mempred.workspace_model import FAMILY, TARGET, VERSION, estimate, grad_add

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"evidence/2026-12-24-offline-operators"
RULES = dict(TARGET, workspace_model=VERSION)
BASE = TrainingPlan(framework_profile="pytorch_2.x_single", sharding_strategy="none")


def test_inventory_and_independent_rows():
    tools = runpy.run_path(str(ROOT/"experiments/2026-12-24-offline-operators/validate.py"))
    survey = runpy.run_path(str(ROOT/"experiments/2026-12-24-a2-operators/collect.py"))
    assert FAMILY.keys() == survey["inventory"]()
    assert set(json.loads((DATA/"inventory.json").read_bytes())["operators"]) <= FAMILY.keys()
    profile = tools["profile"](DATA)
    assert profile == json.loads((DATA/"profile.json").read_bytes())
    replace(BASE, backend=profile)
    with (DATA/"operators.csv").open(encoding="utf8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "holdout"]
    assert len(rows) == 413
    for row in rows:
        assert tools["prediction"](row["sample"], row["phase"]) == int(row["estimated_B"])


def test_shape_rule_recompute_optimizer_and_search(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Offline prediction cannot run a probe")
    monkeypatch.setattr("subprocess.run", forbidden)
    b = ModelGraphBuilder("arbitrary_names")
    x = b.add_input("x", (320, 640), requires_grad=True)
    w = b.add_param("a", "group", (640,))
    with b.block("group", inputs=(x,), checkpoint=True):
        x = b.op("weight_mul", inputs=(x,), params=(w,))
        y = b.op("mean_last", id="reduce", inputs=(x,))
    with b.block("loss", inputs=(y,), is_loss_block=True):
        b.square_mean_loss(y)
    g = b.build()
    plan = replace(BASE, backend=RULES, optimizer="adamw_foreach")
    result = run_prediction(g, plan, quick=True)
    events = {e["op"]: e for e in result.event_table}
    for op in ("reduce", "recompute.reduce"):
        assert events[op]["alloc_bytes"] == 320*2 + 1024
    assert events["reduce.backward.0"]["alloc_bytes"] == 2*320*640*2 + 512
    audit = result.framework_profile["audit"]["workspace_coverage"]
    assert any(r["op"] == "adamw_foreach" and r["status"] == "empirical" for r in audit["operators"])
    report = search_configurations(g, plan, space={})
    assert report["best"]["peak_bytes"] == max(e["peak_bytes"] for e in result.event_table)
    with pytest.raises(ValueError, match="requires matching"):
        replace(plan, backend=dict(RULES, cann="9.3.0"))


def test_tied_layout_and_branch_guards():
    assert grad_add((65536, 1536), "bf16", "NT") == 2*65536*1536+2048
    assert grad_add((65536, 1536), "bf16", "NN") == 0
    assert grad_add((65536, 1536), "fp32", "TN") is None
    assert estimate("topk", "forward", 320, 128, k=6) > estimate("topk", "forward", 320, 128, k=8)
    assert estimate("topk", "forward", 320, 128, k=5) is None
    assert estimate("flash_attention", "forward", 8192, 128) is None


def test_matching_embedding_replaces_accumulator():
    b = ModelGraphBuilder("embedding")
    ids = b.add_input("tokens", (1, 320), dtype="int64")
    w = b.add_param("w", "body", (49152, 1792))
    with b.block("body", inputs=(ids,)):
        y = b.embedding(ids, w, id="lexicon")
    with b.block("loss", inputs=(y,), is_loss_block=True):
        b.square_mean_loss(y)
    r = run_prediction(b.build(), BASE, hardware_profile=RULES, quick=True)
    ev = next(e for e in r.event_table if e["op"] == "lexicon.backward")
    expected = estimate("embedding", "backward", 320, 1792, vocab=49152)
    assert ev["alloc_bytes"] == expected + 2*49152*1792
