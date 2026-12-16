"""Standalone HTML/SVG curve and breakdown visualizations for mempred."""

from __future__ import annotations

import html
import math
from typing import List, Tuple

from .schema import GIB, MIB, PredictionResult


def _downsample_xy(pts: List[Tuple[int, float]], target_n: int = 900) -> List[Tuple[int, float]]:
    if len(pts) <= target_n:
        return pts
    step = max(1, len(pts) // (target_n // 2))
    out: List[Tuple[int, float]] = []
    for i in range(0, len(pts), step):
        chunk = pts[i : i + step]
        p_min = min(chunk, key=lambda p: p[1])
        p_max = max(chunk, key=lambda p: p[1])
        if p_min[0] <= p_max[0]:
            out.append(p_min)
            if p_max is not p_min:
                out.append(p_max)
        else:
            out.append(p_max)
            out.append(p_min)
    return out


def render_prediction_html(res: PredictionResult) -> str:
    """Render an offline standalone HTML report with inline SVG timeline curve."""
    peak_bytes = max(res.cold_peak["peak_bytes"], res.steady_peak["peak_bytes"])
    use_gib = peak_bytes >= 512 * MIB
    unit_div = GIB if use_gib else MIB
    unit_lbl = "GiB" if use_gib else "MiB"

    curve = res.timeline_curve
    n_ev = max(1, len(curve) - 1)
    pts = [(r["event_id"], r["allocated_bytes"] / unit_div) for r in curve]
    ds = _downsample_xy(pts, 900)

    max_val = max((p[1] for p in pts), default=1.0)
    y_ceil = max(1.0, math.ceil(max_val * 1.15 * 10) / 10.0)
    if y_ceil >= 10:
        y_ceil = float(math.ceil(max_val * 1.15))

    w, h = 1140, 380
    pad_l, pad_r, pad_t, pad_b = 72, 28, 36, 48
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    def to_xy(eid: int, val: float) -> str:
        x = pad_l + (eid / n_ev) * pw
        y = pad_t + ph * (1.0 - val / y_ceil)
        return f"{x:.1f},{y:.1f}"

    poly = " ".join(to_xy(eid, v) for eid, v in ds)
    area_pts = f"{pad_l:.1f},{pad_t + ph:.1f} {poly} {pad_l + pw:.1f},{pad_t + ph:.1f}"

    steady_pk = res.steady_peak
    pk_eid = steady_pk["event_id"]
    pk_val = steady_pk["peak_bytes"] / unit_div
    pk_xy = to_xy(pk_eid, pk_val).split(",")

    base_val = res.static_ledger.resident_steady_bytes / unit_div
    base_y = pad_t + ph * (1.0 - base_val / y_ceil)

    phase_colors = {
        "init": "#f1f5f9",
        "forward": "#ffffff",
        "loss": "#fff7ed",
        "backward": "#fef2f2",
        "optimizer": "#eff6ff",
        "zero_grad": "#f0fdf4",
    }
    spans: List[str] = []
    if curve:
        cur_ph = curve[0]["phase"]
        start_e = curve[0]["event_id"]
        for r in [*curve, {"event_id": curve[-1]["event_id"] + 1, "phase": "__end__"}]:
            if r["phase"] != cur_ph:
                x0 = pad_l + (start_e / n_ev) * pw
                x1 = pad_l + (min(n_ev, r["event_id"]) / n_ev) * pw
                fill = phase_colors.get(cur_ph, "#f8fafc")
                spans.append(f'<rect x="{x0:.1f}" y="{pad_t}" width="{max(0.5, x1 - x0):.1f}" height="{ph}" fill="{fill}"/>')
                cur_ph = r["phase"]
                start_e = r["event_id"]

    yticks: List[str] = []
    for i in range(6):
        tv = y_ceil * i / 5.0
        yp = pad_t + ph * (1.0 - i / 5.0)
        yticks.append(
            f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{w - pad_r}" y2="{yp:.1f}" stroke="#e2e8f0" stroke-width="1"/>'
            f'<text x="{pad_l - 8}" y="{yp + 4:.1f}" text-anchor="end" font-size="11" fill="#475569">{tv:.2f}</text>'
        )

    ledger = res.static_ledger
    static_rows = [
        ("Y1 常驻模型权重", ledger.y1_weight),
        ("Y2 独立主权重", ledger.y2_master),
        ("Y3 优化器状态", ledger.y3_optimizer),
        ("Y4 常驻梯度缓冲", ledger.y4_grad_buffer),
        ("Y5 模型缓冲", ledger.y5_model_buffer),
        ("Y6 其他常驻缓冲", ledger.y6_other_buffer),
        ("Y7 分片补齐与量化元数据", ledger.y7_padding_meta),
        ("设备静态合计 S_k", ledger.resident_steady_bytes),
        ("CPU 卸载/主机侧常驻", ledger.cpu_resident_bytes),
    ]
    static_html = "".join(
        f"<tr><td>{html.escape(k)}</td><td>{v:,}</td><td>{v / unit_div:.4f} {unit_lbl}</td></tr>"
        for k, v in static_rows
    )

    live_html = "".join(
        f"<tr><td><code>{html.escape(b['name'])}</code></td><td>{html.escape(b['category'])}</td>"
        f"<td>{html.escape(b['source'])}</td><td>{b['dtype']}</td>"
        f"<td>{b['nbytes']:,}</td><td>{b['nbytes'] / unit_div:.4f} {unit_lbl}</td></tr>"
        for b in steady_pk["top_live_blocks"][:25]
    )

    phase_html = "".join(
        f"<tr><td><code>{html.escape(pk)}</code></td><td>{html.escape(v['op'])}</td>"
        f"<td>{html.escape(v['module'])}</td><td>{v['peak_bytes'] / unit_div:.4f} {unit_lbl}</td>"
        f"<td>{v['dynamic_bytes'] / unit_div:.4f} {unit_lbl}</td></tr>"
        for pk, v in res.phase_peaks.items()
    )

    fw_id = html.escape(str(res.framework_profile.get("profile_id", "")))
    audit = res.framework_profile.get("audit", {})
    audit_text = html.escape(" · ".join([audit.get("mode", "unspecified"), *audit.get("assumptions", [])]))
    lower_val = res.reserved_lower_bound["lower_bound_bytes"] / unit_div

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <title>mempred 显存预测报告 — {html.escape(str(res.model_summary['name']))}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 24px; color: #0f172a; background: #f8fafc; }}
    .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 20px 24px; max-width: 1180px; margin: 0 auto 20px; }}
    h1 {{ font-size: 19px; margin: 0 0 6px; }}
    h2 {{ font-size: 16px; margin: 0 0 12px; }}
    p.sub {{ color: #475569; font-size: 13px; margin: 0 0 14px; }}
    .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 16px; }}
    .kpi {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px 14px; }}
    .kpi .lbl {{ font-size: 12px; color: #64748b; }}
    .kpi .val {{ font-size: 18px; font-weight: 700; margin-top: 2px; }}
    table {{ border-collapse: collapse; width: 100%; font-size: 12.5px; }}
    th, td {{ border: 1px solid #e2e8f0; padding: 6px 10px; text-align: left; }}
    th {{ background: #f1f5f9; }}
    code {{ background: #f1f5f9; padding: 1px 5px; border-radius: 4px; font-size: 11.5px; }}
  </style>
</head>
<body>
  <div class="card">
    <h1>{html.escape(str(res.model_summary['name']))} — 静态常驻 + 计算图/图外峰值预测</h1>
    <p class="sub">框架依据：{audit_text}</p>
    <p class="sub">框架：<code>{fw_id}</code> | 口径：逻辑 <code>allocated</code>（rank {res.rank}, device {res.device_id}） | 总事件数：{len(res.event_table)} | 峰值算子：<code>{html.escape(steady_pk['op'])}</code>（{html.escape(steady_pk['phase'])} / {html.escape(steady_pk['source'])}）</p>
    <div class="kpis">
      <div class="kpi"><div class="lbl">稳态静态基线 S_k</div><div class="val">{base_val:.3f} {unit_lbl}</div></div>
      <div class="kpi"><div class="lbl">稳态全局峰值 (allocated)</div><div class="val" style="color:#dc2626;">{pk_val:.3f} {unit_lbl}</div></div>
      <div class="kpi"><div class="lbl">瞬时动态峰值增量</div><div class="val">{steady_pk['dynamic_bytes'] / unit_div:.3f} {unit_lbl}</div></div>
      <div class="kpi"><div class="lbl">Reserved 物理下界 (碎片未建模)</div><div class="val">&ge; {lower_val:.3f} {unit_lbl}</div></div>
    </div>
    <svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" style="width:100%;height:auto;background:#fff;">
      {''.join(spans)}
      {''.join(yticks)}
      <line x1="{pad_l}" y1="{base_y:.1f}" x2="{w - pad_r}" y2="{base_y:.1f}" stroke="#0ea5e9" stroke-width="1.5" stroke-dasharray="5,4"/>
      <polygon fill="rgba(37,99,235,0.10)" points="{area_pts}"/>
      <polyline fill="none" stroke="#2563eb" stroke-width="2" points="{poly}"/>
      <circle cx="{pk_xy[0]}" cy="{pk_xy[1]}" r="5" fill="#dc2626"/>
      <text x="{pad_l + 8}" y="{max(pad_t + 14, base_y - 5):.1f}" font-size="11" fill="#0284c7">静态基线 S_k = {base_val:.3f} {unit_lbl}</text>
      <text x="{float(pk_xy[0]):.1f}" y="{max(pad_t + 14, float(pk_xy[1]) - 10):.1f}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#b91c1c">Peak {pk_val:.3f} {unit_lbl} ({html.escape(steady_pk['op'])})</text>
      <rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="none" stroke="#94a3b8" stroke-width="1"/>
      <text x="{pad_l - 48}" y="{pad_t + ph / 2:.1f}" transform="rotate(-90 {pad_l - 48} {pad_t + ph / 2:.1f})" text-anchor="middle" font-size="12" fill="#334155">Allocated ({unit_lbl})</text>
      <text x="{pad_l + pw / 2:.1f}" y="{h - 12}" text-anchor="middle" font-size="12" fill="#334155">按计算图与图外运行时事件排序的时间步（Event ID 0 .. {n_ev}）</text>
    </svg>
  </div>

  <div class="card">
    <h2>第一步：静态常驻账本（Y1..Y7 &amp; CPU）</h2>
    <table><thead><tr><th>分项</th><th>字节 (Bytes)</th><th>大小 ({unit_lbl})</th></tr></thead><tbody>{static_html}</tbody></table>
  </div>

  <div class="card">
    <h2>第二步：各训练阶段峰值摘要</h2>
    <table><thead><tr><th>Step:Phase</th><th>峰值算子/事件</th><th>模块</th><th>总占用</th><th>动态增量</th></tr></thead><tbody>{phase_html}</tbody></table>
  </div>

  <div class="card">
    <h2>稳态峰值时刻（Event {pk_eid}）同时存活主要存储块</h2>
    <table><thead><tr><th>名称</th><th>分类</th><th>来源</th><th>精度</th><th>字节 (Bytes)</th><th>大小 ({unit_lbl})</th></tr></thead><tbody>{live_html}</tbody></table>
  </div>
</body>
</html>
"""
