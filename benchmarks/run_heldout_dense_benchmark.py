#!/usr/bin/env python3
"""Benchmark mempred v2 on the 12-case held-out Ascend 910B2 open-source dense LM dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from mempred.engine import _simulate
from mempred import GIB, TrainingPlan, write_prediction_bundle  # noqa: E402
from model_recipes import build_hf_causal_lm_graph  # noqa: E402


def _match_trigger(pred_op: str, measured_trigger: str) -> bool:
    op = pred_op.lower()
    trig = measured_trigger.lower()
    if "adam._foreach_sqrt" in op or "adamw._foreach_sqrt" in op:
        if "_multi_tensor_adam" in trig or "adam.py" in trig:
            return True
    if "log_softmax.backward" in op and ("_log_softmax_backward_data" in trig or "logsoftmaxbackward" in trig):
        return True
    if "softmax.backward" in op and "log_softmax" not in op and ("_softmax_backward_data" in trig or "softmaxbackward" in trig):
        return True
    if "_to_dtype_if_needed" in trig and "foreach_reduce" in trig:
        return op.startswith("fsdp.foreach_reduce.") and op.endswith(".to_dtype")
    if op.startswith("fsdp.foreach_reduce.") and "foreach_reduce" in trig:
        return not op.endswith(".to_dtype")
    if "fsdp.reduce_scatter" in op and "reduce_scatter" in trig:
        return True
    return False


def _subset_stats(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not items:
        return {"cases": 0, "mape_pct": 0.0, "max_abs_error_pct": 0.0, "phase_hits": 0, "trigger_hits": 0, "memgraph2_mape_pct": 0.0}
    return {
        "cases": len(items),
        "mape_pct": round(sum(abs(r["rel_error_pct"]) for r in items) / len(items), 3),
        "max_abs_error_pct": round(max(abs(r["rel_error_pct"]) for r in items), 3),
        "phase_hits": sum(1 for r in items if r["phase_match"]),
        "trigger_hits": sum(1 for r in items if r["trigger_match"]),
        "memgraph2_mape_pct": round(sum(abs(r["memgraph2_error_pct"]) for r in items) / len(items), 3),
    }


def _group_label(item: Dict[str, Any]) -> str:
    if item["world_size"] == 1:
        return "single"
    return "offload" if item["cpu_offload"] else "fsdp"


def _write_markdown(summary: Dict[str, Any], out_path: Path) -> None:
    st = summary["stats"]
    lines = [
        "# Ascend 910B2 12 组开源稠密模型 Held-Out 对账报告（`mempred` v2 纯源码零常数版）",
        "",
        f"- 模型参数量核对：`{summary['exact_param_models']}/{summary['total_models']}` 完全逐元素一致",
        f"- 总体（12 组）：MAPE **`{st['all']['mape_pct']:.2f}%`**（`memgraph-2` 为 `{st['all']['memgraph2_mape_pct']:.2f}%`） | 最大绝对误差 `{st['all']['max_abs_error_pct']:.2f}%` | 触发算子命中 **`{st['all']['trigger_hits']}/12`** | 阶段计数器命中 **`{st['all']['phase_hits']}/12`**",
        f"- 单卡（8 组）：MAPE **`{st['single']['mape_pct']:.2f}%`**（`memgraph-2` 为 `{st['single']['memgraph2_mape_pct']:.2f}%`）",
        f"- 四卡纯 NPU FSDP2（2 组）：MAPE **`{st['fsdp']['mape_pct']:.2f}%`**（`memgraph-2` 为 `{st['fsdp']['memgraph2_mape_pct']:.2f}%`）",
        f"- 四卡 CPU Offload FSDP2（2 组）：MAPE **`{st['offload']['mape_pct']:.2f}%`**（`memgraph-2` 为 `{st['offload']['memgraph2_mape_pct']:.2f}%`）",
        "",
        "| Case | Model | Group | World | Seq | Ckpt | Offload | Pred (GiB) | Meas (GiB) | mempred Err | MG2 Err | Pred Peak Op | Trigger Match | Phase Match |",
        "|---|---|---|---:|---:|:---:|:---:|---:|---:|---:|---:|---|:---:|:---:|",
    ]
    for r in summary["rows"]:
        lines.append(
            f"| `{r['case_id']}` | `{r['model']}` | {r['group']} | {r['world_size']} | {r['seq_len']} | "
            f"{'Y' if r['checkpoint'] else 'N'} | {'Y' if r['cpu_offload'] else 'N'} | "
            f"{r['pred_peak_gib']:.3f} | {r['measured_peak_gib']:.3f} | "
            f"{r['rel_error_pct']:+.2f}% | {r['memgraph2_error_pct']:+.2f}% | "
            f"`{r['pred_peak_op']}` | {'PASS' if r['trigger_match'] else 'MISS'} | {'PASS' if r['phase_match'] else 'MISS'} |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def run_heldout_benchmark(out_dir: Path) -> Dict[str, Any]:
    gt = json.loads((ROOT / "benchmarks" / "heldout_dense_ground_truth.json").read_text(encoding="utf-8"))
    proto = gt["protocol"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    model_param_checks: Dict[str, bool] = {}

    for item in gt["cases"]:
        cid = item["case_id"]
        model_path = ROOT / item["model_config"]
        world = int(item["world_size"])
        graph_spec = build_hf_causal_lm_graph(
            model_path,
            seq_len=int(item["seq_len"]),
            batch_size=int(proto["micro_batch_size"]),
            checkpoint=bool(item["checkpoint"]),
            attention_impl=proto["attention_impl"],
            loss_impl=proto["loss_impl"],
            release_logits_before_backward=bool(proto["release_logits_before_backward"]),
            dtype=proto["weight_dtype"],
        )
        spec_params = graph_spec.manifest.summary()["device_parameter_elements"]
        model_param_checks[item["model"]] = (spec_params == item["parameters"])

        plan = TrainingPlan(
            framework_profile="pytorch_2.10_fsdp2" if world > 1 else "pytorch_2.x_single",
            grad_accum_steps=int(proto["grad_accum_steps"]),
            num_steps=2,
            world_size=world,
            fsdp_size=world,
            rank=0,
            device_id=0,
            sharding_strategy="fsdp2" if world > 1 else "none",
            weight_dtype=proto["weight_dtype"],
            compute_dtype=proto["compute_dtype"],
            reduce_dtype=proto["reduce_dtype_fsdp"] if world > 1 else proto["reduce_dtype_single"],
            grad_dtype=proto["grad_dtype"],
            moment_dtype=proto["moment_dtype"],
            master_dtype=proto["master_dtype"],
            optimizer=proto["optimizer"],
            cpu_offload_params=bool(item["cpu_offload"]),
            cpu_offload_optimizer=bool(item["cpu_offload"]),
            zero_grad_set_to_none=bool(proto["zero_grad_set_to_none"]),
            reshard_after_forward=bool(proto["reshard_after_forward"]),
            all_gather_dual_buffer=bool(proto["all_gather_dual_buffer"]),
            base_runtime_bytes=0,
        )
        res = _simulate(graph_spec, plan)
        write_prediction_bundle(res, out_dir / cid, diagnostic=True)

        pred_b = int(res.steady_peak["peak_bytes"])
        meas_b = int(item["measured_peak_bytes"])
        rel_err = (pred_b - meas_b) / meas_b * 100.0
        trig_match = _match_trigger(res.steady_peak["op"], item["measured_trigger"])
        phase_match = res.steady_peak["phase"] == item["measured_phase"]

        rows.append({
            "case_id": cid,
            "model": item["model"],
            "group": _group_label(item),
            "world_size": world,
            "seq_len": int(item["seq_len"]),
            "checkpoint": bool(item["checkpoint"]),
            "cpu_offload": bool(item["cpu_offload"]),
            "spec_parameters": spec_params,
            "measured_parameters": int(item["parameters"]),
            "param_exact": spec_params == int(item["parameters"]),
            "pred_resident_gib": round(res.static_ledger.resident_steady_bytes / GIB, 3),
            "measured_base_gib": round(item["step3_base_bytes"] / GIB, 3),
            "pred_peak_bytes": pred_b,
            "measured_peak_bytes": meas_b,
            "pred_peak_gib": round(pred_b / GIB, 3),
            "measured_peak_gib": round(meas_b / GIB, 3),
            "rel_error_pct": round(rel_err, 2),
            "memgraph2_error_pct": round(float(item["memgraph2_error_pct"]), 2),
            "pred_peak_op": res.steady_peak["op"],
            "pred_peak_phase": res.steady_peak["phase"],
            "measured_phase": item["measured_phase"],
            "measured_trigger": item["measured_trigger"],
            "trigger_match": trig_match,
            "phase_match": phase_match,
        })

    stats = {
        "all": _subset_stats(rows),
        "single": _subset_stats([r for r in rows if r["group"] == "single"]),
        "fsdp": _subset_stats([r for r in rows if r["group"] == "fsdp"]),
        "offload": _subset_stats([r for r in rows if r["group"] == "offload"]),
    }
    summary = {
        "exact_param_models": sum(1 for v in model_param_checks.values() if v),
        "total_models": len(model_param_checks),
        "model_param_checks": model_param_checks,
        "stats": stats,
        "rows": rows,
    }
    (out_dir / "heldout_dense_reconciliation.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    _write_markdown(summary, out_dir / "heldout_dense_report.md")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "heldout-dense-benchmark")
    args = parser.parse_args()
    summary = run_heldout_benchmark(args.out)

    st = summary["stats"]
    print(
        f"Held-out Dense 910B2 Benchmark: {summary['exact_param_models']}/{summary['total_models']} models exact params | "
        f"TriggerHits={st['all']['trigger_hits']}/12 | CounterPhaseHits={st['all']['phase_hits']}/12 | "
        f"MAPE all={st['all']['mape_pct']:.2f}% (MG2={st['all']['memgraph2_mape_pct']:.2f}%) | "
        f"single={st['single']['mape_pct']:.2f}% | fsdp={st['fsdp']['mape_pct']:.2f}% | "
        f"offload={st['offload']['mape_pct']:.2f}% (MG2={st['offload']['memgraph2_mape_pct']:.2f}%)\n"
    )
    print(f"{'Case':<5} | {'Model':<22} | {'Grp':<7} | {'Pred':>7} | {'Meas':>7} | {'Err%':>7} | {'MG2%':>7} | {'Trig':>4} | {'Pred Peak Op'}")
    print("-" * 116)
    for r in summary["rows"]:
        print(
            f"{r['case_id']:<5} | {r['model']:<22} | {r['group']:<7} | {r['pred_peak_gib']:7.3f} | {r['measured_peak_gib']:7.3f} | "
            f"{r['rel_error_pct']:+6.2f}% | {r['memgraph2_error_pct']:+6.2f}% | {'OK' if r['trigger_match'] else 'NO':>4} | "
            f"{r['pred_peak_op']} ({r['pred_peak_phase']})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
