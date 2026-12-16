#!/usr/bin/env python3
"""Audit report for Qwen4 config & clean plans (flags missing modeling source rather than using snapshot constants)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mempred import TrainingPlan  # noqa: E402


def audit_qwen4_source_requirements(out_dir: Path) -> Dict[str, Any]:
    gt = json.loads((ROOT / "benchmarks" / "qwen4_ground_truth.json").read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []

    for item in gt["cases"]:
        cid = item["case_id"]
        plan = TrainingPlan.from_json(ROOT / item["plan_file"])
        rows.append({
            "case_id": cid,
            "framework_profile": plan.framework_profile,
            "sharding_strategy": plan.sharding_strategy,
            "base_runtime_bytes": plan.base_runtime_bytes,
            "status": "REQUIRES_MODEL_SOURCE",
            "unknown_items": [
                "Custom Qwen4 ops (hc_count, qsa_index_dim, chunk_gated_delta_rule, vision token count, and custom CCE kernel) are not guessed without modeling_*.py source."
            ],
            "measured_alloc_gib": item["measured_alloc_gib"],
        })

    summary = {
        "policy": "zero_empirical_constants",
        "message": (
            "mempred v2 does not embed hardcoded model templates or snapshot-fitted constants. "
            "Supply modeling_qwen4_moe.py + exact ModelGraphSpec to run full predictions on Qwen4 custom ops."
        ),
        "cases": rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "qwen4-benchmark")
    args = parser.parse_args()
    summary = audit_qwen4_source_requirements(args.out)
    print(summary["message"])
    for r in summary["cases"]:
        print(f"  {r['case_id']}: {r['status']} (base_runtime_bytes={r['base_runtime_bytes']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
