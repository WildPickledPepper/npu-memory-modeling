"""Accuracy gates against all 7 measured Ascend 910B2 Qwen4 scenarios."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

from run_qwen4_benchmark import run_benchmark  # noqa: E402


def test_qwen4_seven_scenarios_accuracy_and_peak_locations(tmp_path: Path):
    summary = run_benchmark(tmp_path / "qwen4-bench")
    assert summary["measured_count"] == 7
    assert summary["location_matches"] == 7, f"Expected 7/7 peak locations matched, got {summary['rows']}"
    assert summary["max_abs_error_pct"] <= 5.0
    assert summary["mape_pct"] < 3.0

    by_id = {r["case_id"]: r for r in summary["rows"]}
    s7b = by_id["s7b_npu_fullparam_40l_chunkloss"]
    base_err_pct = abs(s7b["pred_base_gib"] - s7b["measured_base_gib"]) / s7b["measured_base_gib"] * 100.0
    assert base_err_pct <= 1.0

    # Verify serialized artifacts exist
    assert (tmp_path / "qwen4-bench" / "summary.json").is_file()
    assert (tmp_path / "qwen4-bench" / "qwen4_benchmark_report.html").is_file()
    s1_csv = tmp_path / "qwen4-bench" / "s1_fsdp4_offload_baseline" / "event_table.csv"
    assert s1_csv.is_file() and len(s1_csv.read_text(encoding="utf-8").splitlines()) > 100
