"""Accuracy & trigger-location gates against all 12 held-out Ascend 910B2 open-source dense cases."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

from run_heldout_dense_benchmark import _match_trigger, run_heldout_benchmark  # noqa: E402


def test_foreach_reduce_cast_is_not_reduction_input_or_output_allocation():
    stack = "_fsdp_common.py:_to_dtype_if_needed:166 > _fsdp_collectives.py:foreach_reduce:602"
    assert _match_trigger("fsdp.foreach_reduce.unit.to_dtype", stack)
    assert not _match_trigger("fsdp.foreach_reduce.unit", stack)
    assert not _match_trigger("fsdp.reduce_scatter.unit", stack)


def test_heldout_twelve_dense_cases_accuracy_and_triggers(tmp_path: Path):
    summary = run_heldout_benchmark(tmp_path / "heldout-bench")
    assert summary["total_models"] == 6
    assert summary["exact_param_models"] == 6

    st = summary["stats"]
    assert st["all"]["cases"] == 12
    assert st["all"]["trigger_hits"] == 12
    assert st["all"]["phase_hits"] >= 11
    assert st["all"]["mape_pct"] < 1.5
    assert st["fsdp"]["mape_pct"] < 0.5
    assert st["offload"]["mape_pct"] < 2.0

    by_id = {r["case_id"]: r for r in summary["rows"]}
    assert "softmax.backward" in by_id["c2"]["pred_peak_op"]
    assert by_id["e1"]["pred_peak_op"] == "fsdp.foreach_reduce.embedding.to_dtype"
    assert by_id["e2"]["pred_peak_op"] == "fsdp.foreach_reduce.lm_head.to_dtype"
    assert abs(by_id["e2"]["rel_error_pct"]) < 0.5
    assert "softmax.backward" in by_id["f2"]["pred_peak_op"]
    assert (tmp_path / "heldout-bench" / "heldout_dense_reconciliation.json").is_file()
    assert (tmp_path / "heldout-bench" / "e2" / "seal.json").is_file()
