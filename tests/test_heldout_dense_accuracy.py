"""Accuracy & trigger-location gates against all 12 held-out Ascend 910B2 dense cases."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

from run_heldout_dense_benchmark import run_heldout_benchmark  # noqa: E402


def test_heldout_twelve_dense_cases_accuracy_and_triggers(tmp_path: Path):
    summary = run_heldout_benchmark(tmp_path / "heldout-bench")
    assert summary["total_models"] == 6
    assert summary["exact_param_models"] == 6

    st = summary["stats"]
    assert st["all"]["cases"] == 12
    assert st["all"]["trigger_hits"] == 12
    assert st["all"]["phase_hits"] >= 11
    assert st["all"]["mape_pct"] < 2.0
    assert st["offload"]["mape_pct"] < 3.5

    by_id = {r["case_id"]: r for r in summary["rows"]}
    assert "softmax.backward" in by_id["c2"]["pred_peak_op"]
    assert "softmax.backward" in by_id["f2"]["pred_peak_op"]
    assert "foreach_reduce" in by_id["e2"]["pred_peak_op"]
    assert (tmp_path / "heldout-bench" / "heldout_dense_reconciliation.json").is_file()
    assert (tmp_path / "heldout-bench" / "e2" / "seal.json").is_file()
