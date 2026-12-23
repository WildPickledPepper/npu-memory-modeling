"""Structured JSON, sorted CSV/Markdown operator-event tables, and HTML bundle exporter."""

from __future__ import annotations

import csv
import datetime
import hashlib
import json
from pathlib import Path
from typing import Dict

from .schema import GIB, MIB, PredictionResult
from .graph_review import review_blockers
from .visualize import render_prediction_html


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_prediction_bundle(result: PredictionResult, out_dir: Path, *, diagnostic: bool = False) -> Dict[str, str]:
    """Write prediction_summary.json, event_table.csv, event_table.md, curve_report.html, and seal.json."""
    audit = result.framework_profile["audit"]
    review = audit.get("graph_review", {})
    blockers = review_blockers(review)
    if (not diagnostic or audit.get("purpose") == "prediction") and blockers:
        raise ValueError("Complete graph review before sealing: " + ", ".join(blockers))
    if audit.get("purpose") != "prediction" and not diagnostic:
        raise ValueError("Diagnostic simulation is not a prediction; use run_prediction with source evidence")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    summary_path = out / "prediction_summary.json"
    summary_path.write_text(
        json.dumps(result.to_dict(include_events=False), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    csv_path = out / "event_table.csv"
    fieldnames = [
        "event_id",
        "step",
        "microbatch",
        "phase",
        "source",
        "module",
        "op",
        "before_bytes",
        "alloc_bytes",
        "peak_bytes",
        "free_bytes",
        "after_bytes",
        "resident_bytes",
        "dynamic_bytes",
        "note",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in result.event_table:
            writer.writerow({k: row[k] for k in fieldnames})

    pk = result.steady_peak
    use_gib = pk["peak_bytes"] >= 512 * MIB
    div = GIB if use_gib else MIB
    ulbl = "GiB" if use_gib else "MiB"

    top_rows = sorted(
        sorted(result.event_table, key=lambda r: r["peak_bytes"], reverse=True)[:40],
        key=lambda r: r["event_id"],
    )
    lines = [
        f"# `{result.model_summary['name']}` 显存预测事件表与峰值摘要",
        "",
        f"- 框架语义: `{result.framework_profile.get('profile_id')}` ({result.framework_profile.get('framework')} {result.framework_profile.get('version')})",
        *(f"- 假设 {note}" for note in audit.get("assumptions", ())),
        *(f"- 未独立确认的参数 `{key}={value}`" for key, value in audit.get("unverified_plan_values", {}).items()),
        *(f"- 待核验项 {note}" for note in audit.get("warnings", ())),
        f"- 统计口径: `{result.metric_scope}` (`rank={result.rank}`, `device={result.device_id}`)",
        f"- 稳态静态常驻基线: `{result.static_ledger.resident_steady_bytes:,}` B (`{result.static_ledger.resident_steady_bytes / div:.4f} {ulbl}`)",
        f"- 稳态全局峰值: `{pk['peak_bytes']:,}` B (`{pk['peak_bytes'] / div:.4f} {ulbl}`) @ `event_id={pk['event_id']}` (`{pk['op']}`, `{pk['phase']}`)",
        f"- 冷启 Step 1 峰值: `{result.cold_peak['peak_bytes']:,}` B (`{result.cold_peak['peak_bytes'] / div:.4f} {ulbl}`) @ `{result.cold_peak['op']}`",
        "",
        "## 需要核对的分配和释放",
        "",
        "每次只替换一项并重新比较峰值。未定量的工作区按距峰值的差额排序，不能视为零开销。",
        *(f"- `{r['name']}` " + (f"未能重放 {r['skipped']}" if r.get("skipped") else
          f"稳态峰值变化 {r['delta_bytes']:+,} B，触发点 `{r['op']}`") for r in audit.get("plan_impact", ())),
        *(f"- `{r['name']}` {r['window']} 事件 {r['event_id']}，距峰值 {r['headroom_bytes']:,} B，"
          + (f"替换后峰值变化 {r['peak_delta_bytes']:+,} B" if r['peak_delta_bytes'] is not None else "工作区大小未知")
          + f"（{r['reason']}）" for r in audit.get("peak_impact", ())),
        *(f"- `{r['name']}` " + (f"未能重放 {r['skipped']}" if r.get("skipped") else
          f"延迟释放后稳态峰值变化 {r['delta_bytes']:+,} B") for r in audit.get("release_impact", ())),
        "",
        "## 按事件顺序排列的关键高水位算子表 (Top 40 by peak, ordered by `event_id`)",
        "",
        f"| event_id | step | phase | source | module | op | peak ({ulbl}) | dynamic ({ulbl}) |",
        "|---:|---:|---|---|---|---|---:|---:|",
    ]
    for r in top_rows:
        lines.append(
            f"| {r['event_id']} | {r['step']} | {r['phase']} | {r['source']} | {r['module']} | `{r['op']}` | "
            f"{r['peak_bytes'] / div:.4f} | {r['dynamic_bytes'] / div:.4f} |"
        )
    md_path = out / "event_table.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    html_path = out / "curve_report.html"
    html_path.write_text(render_prediction_html(result), encoding="utf-8", newline="\n")

    pkg_dir = Path(__file__).resolve().parent
    engine_hashes = {
        str(p.relative_to(pkg_dir)).replace("\\", "/"): _sha256_file(p)
        for p in sorted(pkg_dir.rglob("*.py"))
    }
    artifact_hashes = {
        "prediction_summary.json": _sha256_file(summary_path),
        "event_table.csv": _sha256_file(csv_path),
        "event_table.md": _sha256_file(md_path),
        "curve_report.html": _sha256_file(html_path),
    }
    seal_payload = {
        "schema_version": "mempred-seal-v3",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "model": result.model_summary.get("name"),
        "framework_profile": result.framework_profile.get("profile_id"),
        "assumption_count": len(audit["assumptions"]),
        "purpose": audit["purpose"],
        "framework_spec_sha256": audit.get("spec_sha256"),
        "model_graph_sha256": audit.get("graph", {}).get("graph_sha256"),
        "rank": result.rank,
        "device_id": result.device_id,
        "resident_steady_bytes": result.static_ledger.resident_steady_bytes,
        "steady_peak_bytes": pk["peak_bytes"],
        "steady_peak_op": pk["op"],
        "steady_peak_phase": pk["phase"],
        "artifacts_sha256": artifact_hashes,
        "engine_source_sha256": engine_hashes,
    }
    canonical = json.dumps(seal_payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    seal_payload["bundle_sha256"] = hashlib.sha256(canonical).hexdigest()

    seal_path = out / "seal.json"
    seal_path.write_text(json.dumps(seal_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

    return {
        "summary_json": str(summary_path),
        "event_table_csv": str(csv_path),
        "event_table_md": str(md_path),
        "curve_report_html": str(html_path),
        "seal_json": str(seal_path),
    }
