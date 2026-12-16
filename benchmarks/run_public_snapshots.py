#!/usr/bin/env python3
"""Benchmark mempred against public real NPU/GPU memory snapshots (ResNet50 Ascend + kapilsh memory_viz)."""

from __future__ import annotations

import argparse
import html
import json
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mempred import MIB, TrainingPlan, load_model_spec, run_prediction, write_prediction_bundle  # noqa: E402


def _parse_resnet_snapshot(pkl_path: Path) -> Dict[str, Any]:
    data = pickle.loads(pkl_path.read_bytes())
    trace = data["device_traces"][0]
    step_starts = [
        i for i, e in enumerate(trace)
        if e["action"] == "alloc" and any(f.get("name") == "train_one_step" and f.get("line") == 10 for f in e.get("frames", []))
    ]
    alloc_at: Dict[int, int] = {}
    cur = pk = 0
    pk_idx = -1
    for i, e in enumerate(trace):
        if e["action"] == "alloc":
            cur += e["size"]
            if cur > pk:
                pk, pk_idx = cur, i
        elif e["action"] == "free_completed":
            cur -= e["size"]
        alloc_at[i] = cur

    init_b = alloc_at[step_starts[0] - 1]
    s1_start, s1_end = step_starts[0], step_starts[1]
    first_zero = next(
        i for i in range(s1_start, s1_end)
        if any(f.get("name") == "train_one_step" and f.get("line") == 15 for f in trace[i].get("frames", []))
    )
    zero_indices = [
        i for i in range(first_zero, s1_end)
        if any(f.get("name") == "train_one_step" and f.get("line") == 15 for f in trace[i].get("frames", []))
    ]
    steady_b = alloc_at[zero_indices[-1]] if zero_indices else alloc_at[s1_end - 1]
    top_frames = [f"{f['filename'].split('/')[-1]}:{f['name']}:{f['line']}" for f in trace[pk_idx].get("frames", [])[:4]]
    return {
        "init_bytes": init_b,
        "peak_bytes": pk,
        "steady_bytes": steady_b,
        "peak_frames": top_frames,
    }


def _parse_kapilsh_snapshot(pkl_path: Path) -> Dict[str, Any]:
    data = pickle.loads(pkl_path.read_bytes())
    segs = data.get("segments", [])
    tr = (data.get("device_traces") or [[]])[0]
    res_bytes = sum(s.get("total_size", 0) for s in segs)
    end_active = sum(b.get("size", 0) for s in segs for b in s.get("blocks", []) if b.get("state") == "active_allocated")
    cur = pk = 0
    pk_idx = -1
    for i, e in enumerate(tr):
        if e["action"] == "alloc":
            cur += e["size"]
            if cur > pk:
                pk, pk_idx = cur, i
        elif e["action"] == "free_completed":
            cur -= e["size"]
    frames = [f"{f['filename'].split('/')[-1]}:{f['name']}:{f['line']}" for f in tr[pk_idx].get("frames", [])[:4]] if pk_idx >= 0 else []
    return {
        "peak_bytes": pk,
        "reserved_bytes": res_bytes,
        "end_active_bytes": end_active,
        "peak_frames": frames,
    }


def run_public_benchmarks(cache_dir: Optional[Path], out_dir: Path) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    results: List[Dict[str, Any]] = []

    # 1. ResNet50 Ascend NPU snapshot
    resnet_model = load_model_spec(ROOT / "configs" / "models" / "resnet50.json")
    resnet_plan = TrainingPlan(
        micro_batch_size=1,
        sequence_length=1,
        num_steps=3,
        world_size=1,
        fsdp_size=1,
        sharding_strategy="none",
        weight_dtype="fp32",
        compute_dtype="fp32",
        reduce_dtype="fp32",
        grad_dtype="fp32",
        master_dtype="none",
        moment_dtype="fp32",
        optimizer="adamw_foreach",
        zero_grad_set_to_none=True,
        activation_checkpointing="none",
        inplace_relu=True,
    )
    resnet_pred = run_prediction(resnet_model, resnet_plan)
    write_prediction_bundle(resnet_pred, out_dir / "resnet50_ascend")

    resnet_pkl = (cache_dir / "ascend-snapshot" / "snapshot_1768383987920985470.pkl") if cache_dir else None
    if resnet_pkl and resnet_pkl.exists():
        act = _parse_resnet_snapshot(resnet_pkl)
        pred_init = resnet_pred.static_ledger.resident_init_bytes
        pred_pk = resnet_pred.cold_peak["peak_bytes"]
        pred_steady = resnet_pred.static_ledger.resident_steady_bytes
        results.append({
            "name": "resnet50_ascend_npu",
            "status": "VERIFIED",
            "pred_init_mib": round(pred_init / MIB, 2),
            "actual_init_mib": round(act["init_bytes"] / MIB, 2),
            "pred_peak_mib": round(pred_pk / MIB, 2),
            "actual_peak_mib": round(act["peak_bytes"] / MIB, 2),
            "peak_rel_err_pct": round((pred_pk - act["peak_bytes"]) / act["peak_bytes"] * 100.0, 3),
            "pred_steady_mib": round(pred_steady / MIB, 2),
            "actual_steady_mib": round(act["steady_bytes"] / MIB, 2),
            "pred_peak_op": resnet_pred.cold_peak["op"],
            "actual_peak_frames": act["peak_frames"],
        })
    else:
        results.append({
            "name": "resnet50_ascend_npu",
            "status": "SKIPPED_CACHE_MISSING",
            "pred_init_mib": round(resnet_pred.static_ledger.resident_init_bytes / MIB, 2),
            "pred_peak_mib": round(resnet_pred.cold_peak["peak_bytes"] / MIB, 2),
            "pred_steady_mib": round(resnet_pred.static_ledger.resident_steady_bytes / MIB, 2),
            "pred_peak_op": resnet_pred.cold_peak["op"],
        })

    # 2. kapilsh/memory_viz 4L Transformer snapshots
    t4_model = load_model_spec(ROOT / "configs" / "models" / "transformer_4l_demo.json")
    cases_4l = [
        ("01-inference-clean.pickle", True, 4),
        ("02-training-adam.pickle", False, 4),
        ("03-fragmented.pickle", False, 2),
        ("10-expandable-segments.pickle", False, 3),
    ]
    for fname, inf_only, steps in cases_4l:
        plan = TrainingPlan(
            micro_batch_size=8,
            sequence_length=256,
            num_steps=steps,
            world_size=1,
            fsdp_size=1,
            sharding_strategy="none",
            weight_dtype="fp32",
            compute_dtype="fp32",
            reduce_dtype="fp32",
            grad_dtype="fp32",
            master_dtype="none",
            moment_dtype="fp32",
            optimizer="adamw_foreach",
            zero_grad_set_to_none=True,
            activation_checkpointing="none",
            attention_impl="flash",
            inference_only=inf_only,
        )
        pred = run_prediction(t4_model, plan)
        write_prediction_bundle(pred, out_dir / f"transformer_4l_{fname.replace('.pickle', '')}")
        pkl = (cache_dir / "kapilsh-memory-viz" / fname) if cache_dir else None
        if pkl and pkl.exists():
            act = _parse_kapilsh_snapshot(pkl)
            pred_pk = pred.steady_peak["peak_bytes"]
            # Note: actual CUDA snapshots include persistent cuBLAS context workspace (~8.12 MiB eval, ~16.25 MiB train)
            results.append({
                "name": f"kapilsh_{fname}",
                "status": "VERIFIED",
                "pred_peak_mib": round(pred_pk / MIB, 2),
                "actual_peak_mib": round(act["peak_bytes"] / MIB, 2),
                "actual_reserved_mib": round(act["reserved_bytes"] / MIB, 2),
                "rel_err_pct": round((pred_pk - act["peak_bytes"]) / act["peak_bytes"] * 100.0, 2),
                "pred_peak_op": pred.steady_peak["op"],
                "pred_peak_phase": pred.steady_peak["phase"],
                "note": "Diff includes unmodeled persistent cuBLAS CUDA workspace (~8.12 MiB eval / ~16.25 MiB train).",
            })
        else:
            results.append({
                "name": f"kapilsh_{fname}",
                "status": "SKIPPED_CACHE_MISSING",
                "pred_peak_mib": round(pred.steady_peak["peak_bytes"] / MIB, 2),
                "pred_peak_op": pred.steady_peak["op"],
            })

    summary = {"benchmarks": results}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    _render_public_html(results, out_dir / "public_benchmark_report.html")
    return summary


def _render_public_html(results: List[Dict[str, Any]], out_path: Path) -> None:
    rows_html = []
    for r in results:
        act_pk = f"{r['actual_peak_mib']:.2f} MiB" if "actual_peak_mib" in r else "—"
        err = (
            f"{r.get('peak_rel_err_pct', r.get('rel_err_pct')):+.2f}%"
            if ("peak_rel_err_pct" in r or "rel_err_pct" in r)
            else "—"
        )
        rows_html.append(
            f"<tr><td><code>{html.escape(r['name'])}</code></td><td>{html.escape(r['status'])}</td>"
            f"<td>{r['pred_peak_mib']:.2f} MiB</td><td>{act_pk}</td><td>{err}</td>"
            f"<td><code>{html.escape(r['pred_peak_op'])}</code></td>"
            f"<td>{html.escape(r.get('note', ''))}</td></tr>"
        )
    doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <title>mempred 公开实测快照基准报告</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 24px; color: #0f172a; background: #f8fafc; }}
    .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 20px 24px; max-width: 1120px; margin: 0 auto; }}
    h1 {{ font-size: 19px; margin: 0 0 8px; }}
    p.sub {{ color: #475569; font-size: 13px; margin: 0 0 14px; }}
    table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
    th, td {{ border: 1px solid #e2e8f0; padding: 7px 10px; text-align: left; }}
    th {{ background: #f1f5f9; }}
    code {{ background: #f1f5f9; padding: 1px 5px; border-radius: 4px; font-size: 12px; }}
  </style>
</head>
<body>
  <div class="card">
    <h1>mempred 公开 NPU/GPU 显存快照验证报告</h1>
    <p class="sub">覆盖 Ascend ResNet50 NPU 快照与 kapilsh/memory_viz 4 层 Transformer 快照（allocated 口径）</p>
    <table>
      <thead><tr><th>样本</th><th>状态</th><th>预测峰值</th><th>实测峰值</th><th>误差</th><th>预测峰值算子</th><th>说明</th></tr></thead>
      <tbody>{''.join(rows_html)}</tbody>
    </table>
  </div>
</body>
</html>
"""
    out_path.write_text(doc, encoding="utf-8", newline="\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "public-benchmarks")
    args = parser.parse_args()
    summary = run_public_benchmarks(args.cache_dir, args.out)
    for r in summary["benchmarks"]:
        print(json.dumps(r, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
