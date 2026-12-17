"""Tests for non-Transformer (ResNet50) and 4L Transformer public snapshot benchmarks."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from mempred.engine import _simulate
from mempred import MIB, ModelGraphSpec, TrainingPlan  # noqa: E402
from model_recipes import build_simple_transformer_graph  # noqa: E402


def test_resnet50_via_generic_ir_matches_ascend_snapshot_exact():
    g = ModelGraphSpec.from_json(ROOT / "skills" / "npu-memory-modeling" / "examples" / "resnet50_graph.json")
    p = TrainingPlan.from_json(ROOT / "skills" / "npu-memory-modeling" / "examples" / "resnet50_plan.json")
    res = _simulate(g, p)

    assert len(g.manifest.parameters) == 161
    assert len(g.manifest.buffers) == 159
    assert res.static_ledger.resident_init_bytes == 94_326_992
    assert round(res.static_ledger.resident_init_bytes / MIB, 2) == 89.96
    assert round(res.cold_peak["peak_bytes"] / MIB, 2) == 449.66
    assert res.cold_peak["op"] == "adam._foreach_sqrt:fc.bias"
    assert res.event_table[-1]["after_bytes"] == res.static_ledger.resident_steady_bytes


def test_simple_transformer_4l_conservation():
    g = build_simple_transformer_graph(ROOT / "configs" / "models" / "transformer_4l_demo.json", batch_size=8, seq_len=256)
    p_train = TrainingPlan(
        framework_profile="pytorch_2.x_single",
        world_size=1,
        fsdp_size=1,
        sharding_strategy="none",
        weight_dtype="fp32",
        compute_dtype="fp32",
        reduce_dtype="fp32",
        grad_dtype="fp32",
        moment_dtype="fp32",
        optimizer="adamw_foreach",
    )
    r_train = _simulate(g, p_train)
    assert r_train.event_table[-1]["after_bytes"] == r_train.static_ledger.resident_steady_bytes
    assert r_train.steady_peak["phase"] == "backward"
