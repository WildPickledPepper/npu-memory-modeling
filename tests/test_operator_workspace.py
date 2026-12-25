from dataclasses import replace
import csv
import json
from pathlib import Path
import runpy

import pytest

from mempred import ModelGraphBuilder, TrainingPlan, run_prediction
from mempred.engine import _simulate_events


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "evidence/2026-12-24-a2-operators"
SINGLE = TrainingPlan(framework_profile="pytorch_2.x_single", sharding_strategy="none")


def profile():
    return json.loads((DATA / "profile.json").read_bytes())


def test_inventory_and_checked_allocations():
    tools = runpy.run_path(str(ROOT / "experiments/2026-12-24-a2-operators/collect.py"))
    records = {}
    kinds = set()
    with (DATA / "survey.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            for field in ("plans", "inputs", "requests", "events"):
                row[field] = json.loads(row[field])
            kinds.add(row["name"].split(".")[0])
            hit = tools["export"](row)
            if hit:
                records[hit[0]] = hit[1]
    assert tools["inventory"]() <= kinds
    assert records == profile()["aclnn_ops"]["records"]


def test_tied_add_layout_inplace_and_missing():
    b = ModelGraphBuilder("shared")
    w = b.add_param("w", "body", (151936, 1024))
    ids = b.add_input("ids", (1, 512), dtype="int64")
    with b.block("body", wrap_unit="body", inputs=(ids,)):
        x = b.embedding(ids, w)
        y = b.linear(x, w)
    with b.block("loss", inputs=(y,), is_loss_block=True):
        b.square_mean_loss(y)
    graph = b.build()
    config = profile()
    def blocks(cfg):
        g, _, _ = _simulate_events(graph, replace(SINGLE, backend=cfg), None, cfg)
        return [s for s in g.blocks if s.name == "grad.accumulate_tied.w.workspace"]
    ws = blocks(config)
    assert len(ws) == SINGLE.num_steps
    assert all(s.nbytes == 311166976 and s.born_event == s.last_event for s in ws)
    assert not blocks(dict(config, tied_grad_add="inplace"))
    assert not blocks({k: v for k, v in config.items() if k != "aclnn_matmul"})
    with pytest.raises(ValueError, match="environment mismatch"):
        replace(SINGLE, backend=dict(config, hardware="910B2"))


def test_workspace_is_local_and_matches_shape_dtype_and_checkpoint():
    def build(n=32, dtype="bf16"):
        b = ModelGraphBuilder("selection")
        x = b.add_input("x", (n, 128), dtype=dtype, requires_grad=True)
        with b.block("body", inputs=(x,), checkpoint=True):
            y, _ = b.op("topk", id="select", inputs=(x,), attrs={"k": 4}, outputs=("v", "idx"))
        with b.block("loss", inputs=(y,), is_loss_block=True):
            b.square_mean_loss(y)
        return b.build()
    cfg = profile()
    for graph, hit in ((build(), True), (build(33), False), (build(dtype="fp32"), False)):
        base = run_prediction(graph, SINGLE, quick=True)
        result = run_prediction(graph, SINGLE, hardware_profile=cfg, quick=True)
        pairs = list(zip(base.event_table, result.event_table, strict=True))
        assert all(a["after_bytes"] == b["after_bytes"] for a, b in pairs)
        diffs = {a["op"]: b["alloc_bytes"]-a["alloc_bytes"] for a, b in pairs if a["alloc_bytes"] != b["alloc_bytes"]}
        assert diffs == ({"select": 16785408, "recompute.select": 16785408,
                          "select.backward.scatter": 16778752} if hit else {})
