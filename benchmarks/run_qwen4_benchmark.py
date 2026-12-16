#!/usr/bin/env python3
"""Benchmark mempred across all 7 measured Qwen4 Ascend 910B2 scenarios + S7a & 256E previews."""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mempred import GIB, TrainingPlan, load_model_spec, run_prediction, write_prediction_bundle  # noqa: E402


def _match_location(op_name: str, module: str, expected_substrings: List[str], expected_cat: str) -> bool:
    if expected_cat == "linear_layer_backward":
        # Linear layers are indices where (idx + 1) % 4 != 0
        if module.startswith("layer."):
            try:
                idx = int(module.split(".", 1)[1])
                if (idx + 1) % 4 != 0 and "backward" in op_name:
                    return True
            except ValueError:
                pass
    if expected_cat == "bottom_linear_layer_backward":
        return module in ("layer.0", "layer.1") and "backward" in op_name
    return any(sub in op_name or sub in module for sub in expected_substrings)


def _render_dashboard(rows: List[Dict[str, Any]], out_path: Path) -> None:
    w, h = 1120, 380
    pad_l, pad_r, pad_t, pad_b = 70, 30, 40, 70
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    measured_rows = [r for r in rows if r["status"] == "MEASURED"]
    max_y = max(max(r["pred_peak_gib"], r["measured_alloc_gib"]) for r in measured_rows) * 1.15
    y_ceil = max(10.0, float(int(max_y + 4) // 5 * 5))

    bars: List[str] = []
    n = len(measured_rows)
    grp_w = pw / max(1, n)
    bw = grp_w * 0.30
    for idx, r in enumerate(measured_rows):
        cx = pad_l + (idx + 0.5) * grp_w
        h_m = ph * (r["measured_alloc_gib"] / y_ceil)
        h_p = ph * (r["pred_peak_gib"] / y_ceil)
        y_m = pad_t + ph - h_m
        y_p = pad_t + ph - h_p
        bars.append(
            f'<rect x="{cx - bw - 3:.1f}" y="{y_m:.1f}" width="{bw:.1f}" height="{h_m:.1f}" fill="#2563eb" rx="3"/>'
            f'<rect x="{cx + 3:.1f}" y="{y_p:.1f}" width="{bw:.1f}" height="{h_p:.1f}" fill="#ef4444" rx="3"/>'
            f'<text x="{cx - bw / 2 - 3:.1f}" y="{y_m - 5:.1f}" text-anchor="middle" font-size="10.5" fill="#1e3a8a">{r["measured_alloc_gib"]:.2f}</text>'
            f'<text x="{cx + bw / 2 + 3:.1f}" y="{y_p - 5:.1f}" text-anchor="middle" font-size="10.5" fill="#991b1b">{r["pred_peak_gib"]:.2f}</text>'
            f'<text x="{cx:.1f}" y="{pad_t + ph + 18}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155">{html.escape(r["short_id"])}</text>'
            f'<text x="{cx:.1f}" y="{pad_t + ph + 34}" text-anchor="middle" font-size="10.5" fill="#64748b">{r["rel_error_pct"]:+.2f}%</text>'
        )

    yticks: List[str] = []
    for t in range(0, int(y_ceil) + 1, 5):
        yp = pad_t + ph * (1.0 - t / y_ceil)
        yticks.append(
            f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{w - pad_r}" y2="{yp:.1f}" stroke="#e2e8f0" stroke-width="1"/>'
            f'<text x="{pad_l - 8}" y="{yp + 4:.1f}" text-anchor="end" font-size="11" fill="#475569">{t}</text>'
        )

    tbl_rows = "".join(
        f"<tr><td><code>{html.escape(r['case_id'])}</code></td><td>{r['status']}</td>"
        f"<td>{r['pred_base_gib']:.3f} GiB</td><td>{r['pred_peak_gib']:.3f} GiB</td>"
        f"<td>{r['measured_alloc_gib']:.3f} GiB</td>"
        f"<td>{r['rel_error_pct']:+.2f}%</td>"
        f"<td><code>{html.escape(r['pred_peak_op'])}</code></td>"
        f"<td>{'PASS' if r['location_match'] else 'MISS'}</td></tr>"
        if r["status"] == "MEASURED"
        else f"<tr><td><code>{html.escape(r['case_id'])}</code></td><td>{r['status']}</td>"
             f"<td>{r['pred_base_gib']:.3f} GiB</td><td>{r['pred_peak_gib']:.3f} GiB</td>"
             f"<td>—</td><td>—</td><td><code>{html.escape(r['pred_peak_op'])}</code></td><td>PREVIEW</td></tr>"
        for r in rows
    )

    doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <title>mempred vs Ascend 910B2 Qwen4 实测全场景对账报告</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 24px; color: #0f172a; background: #f8fafc; }}
    .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 20px 24px; max-width: 1180px; margin: 0 auto 20px; }}
    h1 {{ font-size: 19px; margin: 0 0 8px; }}
    p.sub {{ color: #475569; font-size: 13px; margin: 0 0 14px; }}
    .legend {{ display: flex; gap: 24px; font-size: 13px; margin-bottom: 12px; }}
    table {{ border-collapse: collapse; width: 100%; font-size: 12.5px; }}
    th, td {{ border: 1px solid #e2e8f0; padding: 7px 10px; text-align: left; }}
    th {{ background: #f1f5f9; }}
    code {{ background: #f1f5f9; padding: 1px 5px; border-radius: 4px; font-size: 11.5px; }}
  </style>
</head>
<body>
  <div class="card">
    <h1>mempred 计算图 + 图外运行时预测 vs 昇腾 910B2 实测峰值（allocated 口径）</h1>
    <p class="sub">7 组实测对齐场景（S1–S6, S7b）+ S7a LoRA / 256E 预测推演</p>
    <div class="legend">
      <span><span style="display:inline-block;width:12px;height:12px;background:#2563eb;border-radius:2px;"></span> 910B2 快照实测 (GiB)</span>
      <span><span style="display:inline-block;width:12px;height:12px;background:#ef4444;border-radius:2px;"></span> mempred 纯离线预测 (GiB)</span>
    </div>
    <svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" style="width:100%;height:auto;background:#fff;">
      {''.join(yticks)}
      {''.join(bars)}
      <rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="none" stroke="#94a3b8" stroke-width="1"/>
      <text x="{pad_l - 46}" y="{pad_t + ph / 2:.1f}" transform="rotate(-90 {pad_l - 46} {pad_t + ph / 2:.1f})" text-anchor="middle" font-size="12" fill="#334155">Peak Allocated (GiB)</text>
    </svg>
  </div>
  <div class="card">
    <h1>逐场景静态底座、峰值大小与峰值位置对账表</h1>
    <table>
      <thead><tr><th>场景</th><th>状态</th><th>静态基线</th><th>预测峰值</th><th>实测峰值</th><th>相对误差</th><th>预测峰值算子</th><th>位置命中</th></tr></thead>
      <tbody>{tbl_rows}</tbody>
    </table>
  </div>
</body>
</html>
"""
    out_path.write_text(doc, encoding="utf-8", newline="\n")


def run_benchmark(out_dir: Path) -> Dict[str, Any]:
    gt = json.loads((ROOT / "benchmarks" / "qwen4_ground_truth.json").read_text(encoding="utf-8"))
    model_64e = load_model_spec(ROOT / "configs" / "models" / "qwen4_moe_64e.json")
    model_256e = load_model_spec(ROOT / "configs" / "models" / "qwen4_35b_a3b_256e.json")

    out_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []

    for item in gt["cases"]:
        cid = item["case_id"]
        short_id = cid.split("_", 1)[0].upper()
        plan = TrainingPlan.from_json(ROOT / item["plan_file"])
        res = run_prediction(model_64e, plan)
        write_prediction_bundle(res, out_dir / cid)

        pred_base = res.static_ledger.resident_steady_bytes / GIB
        pred_pk = res.steady_peak["peak_bytes"] / GIB
        meas_pk = item["measured_alloc_gib"]
        rel_err = (pred_pk - meas_pk) / meas_pk * 100.0
        loc_match = _match_location(
            res.steady_peak["op"],
            res.steady_peak["module"],
            item["expected_op_substrings"],
            item["expected_location_category"],
        )
        rows.append({
            "case_id": cid,
            "short_id": short_id,
            "status": "MEASURED",
            "pred_base_gib": round(pred_base, 3),
            "measured_base_gib": item["measured_base_gib"],
            "pred_peak_gib": round(pred_pk, 3),
            "measured_alloc_gib": meas_pk,
            "measured_reserved_gib": item["measured_reserved_gib"],
            "rel_error_pct": round(rel_err, 2),
            "pred_peak_op": res.steady_peak["op"],
            "pred_peak_module": res.steady_peak["module"],
            "pred_peak_phase": res.steady_peak["phase"],
            "measured_peak_location": item["measured_peak_location"],
            "location_match": loc_match,
        })

    # Previews: S7a (64E LoRA) & S1 (256E official config)
    for cid, mspec, pfile in [
        ("s7a_npu_lora_40l_preview", model_64e, ROOT / "configs" / "plans" / "qwen4_s7a_npu_lora_40l.json"),
        ("s1_256e_official_preview", model_256e, ROOT / "configs" / "plans" / "qwen4_s1_fsdp4_offload.json"),
    ]:
        res = run_prediction(mspec, TrainingPlan.from_json(pfile))
        write_prediction_bundle(res, out_dir / cid)
        rows.append({
            "case_id": cid,
            "short_id": cid.split("_", 1)[0].upper(),
            "status": "PREVIEW",
            "pred_base_gib": round(res.static_ledger.resident_steady_bytes / GIB, 3),
            "measured_base_gib": None,
            "pred_peak_gib": round(res.steady_peak["peak_bytes"] / GIB, 3),
            "measured_alloc_gib": None,
            "measured_reserved_gib": None,
            "rel_error_pct": None,
            "pred_peak_op": res.steady_peak["op"],
            "pred_peak_module": res.steady_peak["module"],
            "pred_peak_phase": res.steady_peak["phase"],
            "measured_peak_location": None,
            "location_match": None,
        })

    measured = [r for r in rows if r["status"] == "MEASURED"]
    mape = sum(abs(r["rel_error_pct"]) for r in measured) / len(measured)
    max_abs = max(abs(r["rel_error_pct"]) for r in measured)
    loc_hits = sum(1 for r in measured if r["location_match"])

    summary = {
        "measured_count": len(measured),
        "location_matches": loc_hits,
        "mape_pct": round(mape, 3),
        "max_abs_error_pct": round(max_abs, 3),
        "rows": rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    _render_dashboard(rows, out_dir / "qwen4_benchmark_report.html")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "qwen4-benchmark")
    args = parser.parse_args()
    summary = run_benchmark(args.out)

    print(f"Qwen4 Benchmark: {summary['location_matches']}/{summary['measured_count']} peak locations matched | "
          f"MAPE={summary['mape_pct']:.2f}% | MaxAbsErr={summary['max_abs_error_pct']:.2f}%\n")
    print(f"{'Case':<34} | {'Base':>6} | {'Pred':>7} | {'Meas':>7} | {'Err%':>7} | {'Hit':>4} | {'Pred Peak Op'}")
    print("-" * 112)
    for r in summary["rows"]:
        if r["status"] == "MEASURED":
            print(f"{r['case_id']:<34} | {r['pred_base_gib']:6.3f} | {r['pred_peak_gib']:7.3f} | "
                  f"{r['measured_alloc_gib']:7.3f} | {r['rel_error_pct']:+6.2f}% | "
                  f"{'OK' if r['location_match'] else 'NO':>4} | {r['pred_peak_op']} ({r['pred_peak_module']})")
        else:
            print(f"{r['case_id']:<34} | {r['pred_base_gib']:6.3f} | {r['pred_peak_gib']:7.3f} | "
                  f"{'—':>7} | {'—':>7} | {'PRE':>4} | {r['pred_peak_op']} ({r['pred_peak_module']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
