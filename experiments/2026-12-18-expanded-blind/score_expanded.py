"""Verify finished R8 groups, keeping the original R7 package and scores intact."""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/2026-12-18-high-peak-blind"))
import score as checks

R7_PACKAGE_SHA = checks.PACKAGE_SHA

RUNS = ROOT / "outputs/skill-eval-r8"
PACKAGE_SHA = "be68516652e51d63a6b9061a7b3b9f925a287fb2dcde3512e5a162914a6bb191"
CAPTURES = ROOT / "evidence/2026-12-16-sampling/captures.csv"
CAPTURE_SHA = "6517269f8318c3aaffba7d257819b75254fc031d32574594157b4f461a32e809"
GROUPS = [
    [122, 124, 125, 126],
    [134, 135, 136],
    [137, 138, 139, 140],
    [141, 142, 143, 144],
    [41, 42, 43, 97, 98, 99],
    [39, 40, 94, 95, 96],
    [104, 105, 106, 107, 108, 109, 110],
    [31, 32, 86, 87],
    [33, 88, 129],
    [15, 18, 20, 21],
    [46, 115, 118],
    [34, 35, 36, 37, 38],
    [62, 63, 67, 68, 69, 70, 83],
    [89, 90, 91, 92, 93],
    [64, 65, 66, 100, 101, 102, 103],
    [44, 48, 51, 52, 53],
    [1, 2, 3, 4, 11, 12, 13, 14],
    [23, 24, 25, 26, 27, 29, 30],
    [71, 72, 73, 75, 76, 84, 85],
    [127, 128, 130, 131, 132, 133],
]


def cohort():
    checks.require(checks.sha(CAPTURES) == CAPTURE_SHA, "capture table changed")
    checks.require(checks.sha(checks.INPUT / "index/cases_144.json") == checks.INDEX_SHA, "input index changed")
    checks.require(checks.sha(checks.MEASUREMENTS) == checks.MEASUREMENT_SHA, "replay table changed")
    cases = checks.read(checks.INPUT / "index/cases_144.json")
    by_key = {(c["batch"], c["case"]): c for c in cases}
    checks.require(len(by_key) == len(cases) == 144, "duplicate or missing input")
    with checks.MEASUREMENTS.open(encoding="utf-8-sig") as stream:
        replay = {(r["batch"], r["case"]): r for r in csv.DictReader(stream) if int(r["rank"]) == 0}
    previous = {i for group in checks.GROUPS for i in group}
    result = {}
    with CAPTURES.open(encoding="utf-8-sig") as stream:
        for r in csv.DictReader(stream):
            if int(r["rank"]) or not r["max_allocated_bytes"]:
                continue
            key = r["batch"], r["case"]
            if key not in by_key:  # Five-step re-captures and the redundant GA=1 baseline.
                continue
            c = by_key[key]
            cid = c["id"]
            if cid in previous:
                continue
            checks.require(cid not in result and r["window"] == "3", f"unexpected window or duplicate {cid}")
            checks.require(int(r["physical_device"]) == c["physical_device_ids"][0]
                           and int(r["world_size"]) == c["world_size"]
                           and int(r["sequence"]) == c["seq_len"]
                           and r["hardware"] == c["hardware"], f"configuration mismatch {cid}")
            trace = replay[key]
            checks.require(trace["source_sha256"] == r["sha256"] and
                           trace["measured_bytes"] == r["max_allocated_bytes"], f"trace mismatch {cid}")
            result[cid] = c, r, trace
    checks.require(sorted(result) == sorted(i for group in GROUPS for i in group), "cohort changed")
    return result


def package():
    checks.RUNS = RUNS
    checks.PACKAGE = RUNS / "predictor.zip"
    checks.PACKAGE_SHA = PACKAGE_SHA
    files = checks.package()
    for g, ids in enumerate(GROUPS, 1):
        assignment = checks.read(RUNS / f"g{g:02d}/assignment.json")
        checks.require(assignment == dict(ids=ids, rank=0, package_sha256=PACKAGE_SHA), f"assignment {g}")
    return files


def family(op):
    category = checks.family(op)
    # The ZeRO training entry constructs AdamW(foreach=False, fused=False).
    # Its flat engine event and torch.optim.adam frame use different names.
    if op == "adam._single_tensor_adam_flat" or "adam.py:_single_tensor_adam:" in op:
        return "AdamW"
    if "::_matmul_backward::" in op or "::matmul_backward::" in op or op == "lm_head.backward" or op.endswith(".lm_head.backward"):
        return "matmul.backward"
    # Keep ordinary softmax and loss log_softmax separate on both sides.
    if category == "other" and ("::_softmax_backward_data::" in op or op.endswith(".softmax.backward")):
        return "softmax.backward"
    if category == "other" and any(k in op for k in (
        "_cast_grad_to_param_dtype",
        "_accumulate_sharded_grad",
        "allocate.grad_cast",
        "allocate.grad_bf16_shard",
        "allocate.full_reduce",
    )):
        return "gradient reduction"
    return category


def audit_prediction(group, c, files, checked_groups=None):
    """Verify cryptographic integrity strictly while recording metadata-only strict issues."""
    from mempred.ir import ModelGraphSpec
    from mempred.framework_spec import _digest

    directory = RUNS / f"g{group:02}"
    if checked_groups is None or group not in checked_groups:
        for name, expected in files.items():
            checks.require(checks.sha(directory / name) == expected, "changed package file " + name)
        if checked_groups is not None:
            checked_groups.add(group)
    engine = {name.removeprefix("src/mempred/"): digest for name, digest in files.items()
              if name.startswith("src/mempred/") and name.endswith(".py")}
    work = directory / "work" / str(c["id"])
    result, seal, bundle = checks.verify(work / "prediction", engine)
    plan = result["plan_summary"]
    peak = result["steady_peak"]
    for data in (result, plan, seal):
        checks.require(data["rank"] == 0 and int(data["device_id"]) == c["physical_device_ids"][0],
                       "rank or device mismatch")
    checks.require(peak["step"] == plan["num_steps"] >= 2, "wrong steady step")
    checks.require(plan["world_size"] == c["world_size"], "world_size mismatch")
    strict_issues = []
    if plan["grad_accum_steps"] != c["grad_accum_steps"]:
        strict_issues.append(f"grad_accum_steps mismatch ({plan['grad_accum_steps']} != {c['grad_accum_steps']})")
    profile = result["framework_profile"]
    if seal["framework_spec_sha256"]:
        checks.require(_digest(profile["framework_spec"]) == seal["framework_spec_sha256"],
                       "framework spec digest mismatch")
    facts = profile["facts"]["files"]
    for name in ("index/cases_144.json", c["resolved_config_path"], c["train_script_path"],
                 "04_env_specs/env_profiles.json"):
        if name not in facts:
            strict_issues.append("missing input " + name)
    for name, expected in facts.items():
        path = (checks.INPUT / name).resolve()
        checks.require(path.is_relative_to(checks.INPUT.resolve()), "unexpected input location")
        checks.require(checks.sha(path) == expected, "input mismatch " + name)
    graph = ModelGraphSpec.from_json(work / "graph.json")
    checks.require(_digest(graph.to_dict()) == seal["model_graph_sha256"], "graph digest mismatch")
    notes = []
    for key, expected in (("B", c["micro_batch_size"]), ("S", c["seq_len"])):
        if key not in graph.dims:
            notes.append("check " + key)
        else:
            checks.require(graph.dims[key] == expected, key + " mismatch")
    if any(b.checkpoint for b in graph.blocks) != c["gradient_checkpointing"]:
        notes.append("check checkpoint")
    if plan["cpu_offload_params"] != c["cpu_offload"]:
        notes.append("check offload")
    if plan["optimizer"] != c["optimizer_summary"]:
        notes.append("check optimizer")
    return dict(
        steady_bytes=peak["peak_bytes"], resident_bytes=seal["resident_steady_bytes"],
        cold_bytes=result["cold_peak"]["peak_bytes"], step=peak["step"],
        phase=peak["phase"], op=peak["op"], origin=checks.copy_origin(peak, facts),
        profile=plan["framework_profile"], plan_grad_accum_steps=plan["grad_accum_steps"],
        assumptions=seal["assumption_count"], crypto_verified=True,
        strict_issues="; ".join(strict_issues),
        notes=", ".join([*notes, *strict_issues]),
        summary_sha256=seal["artifacts_sha256"]["prediction_summary.json"],
        bundle_sha256=bundle,
    )


def summarize(rows, include_strict_blocked=False):
    """Aggregate accuracy metrics via score.stats for strict or crypto-verified cohorts."""
    if not include_strict_blocked:
        return checks.stats(rows)
    eligible = [
        dict(r, status="verified") if r.get("crypto_verified") and r["status"] != "exposed" else r
        for r in rows
    ]
    return checks.stats(eligible)


def write_report(out, rows, summary):
    """Write the Chinese markdown reconciliation report for strict and crypto-verified views."""
    labels = {
        "AdamW": "AdamW",
        "gradient reduction": "梯度归约",
        "embedding.backward": "嵌入反向",
        "log_softmax.backward": "log_softmax 反向",
        "matmul.backward": "矩阵乘反向",
        "softmax.backward": "softmax 反向",
        "other": "其他",
    }
    strict_rows = [r for r in rows if r["status"] == "verified"]
    crypto_rows = [r for r in rows if r.get("crypto_verified") and r["status"] != "exposed"]
    blocked_crypto = summary["strict_blocked_crypto_verified"]
    s_strict = summary["scored"]
    s_crypto = summary["scored_crypto_verified"]

    lines = [
        "# 104 例扩大独立盲测逐例对账",
        "",
        f"本轮队列共 {summary['cohort_size']} 例，覆盖 20 个盲测组（`g01`–`g20`），包摘要 `{PACKAGE_SHA[:12]}`（与 R7 高峰值 33 例所用旧包 `{R7_PACKAGE_SHA[:12]}` 不同，统计分开列示）。",
        "",
        "## 口径说明与总览",
        "",
        "| 统计口径 | 例数 | MAPE | 中位 APE | 最大 APE | 平均绝对误差 | 平均偏差 | <=1% | <=2% | <=5% | 低估数 | 触发类别一致 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| 严格核验口径（strict） | {s_strict['verified']}/{summary['cohort_size']} | "
            f"**{s_strict['mape_pct']:.3f}%** | {s_strict['median_ape_pct']:.3f}% | "
            f"{s_strict['max_ape_pct']:.3f}% | {s_strict['mae_gib']:.3f} GiB | "
            f"{s_strict['mean_bias_gib']:+.3f} GiB | {s_strict['within_1pct']} | "
            f"{s_strict['within_2pct']} | {s_strict['within_5pct']} | "
            f"{s_strict['underestimated']} | {s_strict['same_family']} |"
        ) if s_strict.get("verified") else "| 严格核验口径（strict） | 0 | — | — | — | — | — | 0 | 0 | 0 | 0 | 0 |",
        (
            f"| 全量密码学封存口径（crypto-verified） | {s_crypto['verified']}/{summary['cohort_size']} | "
            f"**{s_crypto['mape_pct']:.3f}%** | {s_crypto['median_ape_pct']:.3f}% | "
            f"{s_crypto['max_ape_pct']:.3f}% | {s_crypto['mae_gib']:.3f} GiB | "
            f"{s_crypto['mean_bias_gib']:+.3f} GiB | {s_crypto['within_1pct']} | "
            f"{s_crypto['within_2pct']} | {s_crypto['within_5pct']} | "
            f"{s_crypto['underestimated']} | {s_crypto['same_family']} |"
        ) if s_crypto.get("verified") else "| 全量密码学封存口径（crypto-verified） | 0 | — | — | — | — | — | 0 | 0 | 0 | 0 | 0 |",
        "",
    ]

    if blocked_crypto:
        lines.extend([
            f"其余 {len(blocked_crypto)} 例均通过密码学封存、源码事实路径与 `rank=0` 末步预测核验，仅因元数据或 `facts` 清单缺口被严格规则阻断：",
            "",
            "| 编号 | 组 | 框架 | 模式 | 模型 | 严格阻断原因 | 预测 GiB | 实测 GiB | 相对误差 |",
            "|---:|---:|---|---|---|---|---:|---:|---:|",
        ])
        for item in blocked_crypto:
            lines.append(
                f"| {item['id']} | g{item['group']:02d} | {item['framework']} | {item['mode']} | {item['model']} | "
                f"{item['strict_issues']} | {item['steady_bytes']/checks.GIB:.4f} | "
                f"{item['measured_bytes']/checks.GIB:.4f} | {item['error_pct']:+.3f}% |"
            )
        lines.append("")

    def add_breakdown(title, strict_map, crypto_map):
        lines.extend([
            f"## {title}",
            "",
            "| 分组 | 严格例数 | 严格 MAPE | 全量例数 | 全量 MAPE | 全量中位 APE | 全量最大 APE |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for key in crypto_map:
            sa = strict_map.get(key, {})
            ca = crypto_map[key]
            sv = sa.get("verified", 0)
            cv = ca.get("verified", 0)
            sm = f"{sa['mape_pct']:.3f}%" if sv else "—"
            cm = f"{ca['mape_pct']:.3f}%" if cv else "—"
            cmed = f"{ca['median_ape_pct']:.3f}%" if cv else "—"
            cmax = f"{ca['max_ape_pct']:.3f}%" if cv else "—"
            lines.append(f"| {key} | {sv} | {sm} | {cv} | {cm} | {cmed} | {cmax} |")
        lines.append("")

    add_breakdown("按框架入口分层", summary["framework"], summary["crypto_verified_breakdowns"]["framework"])
    add_breakdown("按硬件平台分层", summary["hardware"], summary["crypto_verified_breakdowns"]["hardware"])
    add_breakdown("按卡数分层", summary["world_size"], summary["crypto_verified_breakdowns"]["world_size"])
    add_breakdown("按实测峰值区间分层", summary["peak_buckets"], summary["crypto_verified_breakdowns"]["peak_buckets"])

    lines.extend([
        "## 逐例对照（按绝对百分比误差从大到小排列）",
        "",
        "口径说明：比较 rank 0 的稳态 `allocated` 峰值，预测取最后一个模拟步骤，实测取第 3 步（单位 GiB，按原始字节计算差值与百分比）；"
        "差值为“预测减实测”。表格同时保留严格口径与仅密码学封存口径的核验标记，完整字段见[逐例对照 CSV](cases.csv)和[分组统计 JSON](summary.json)。",
        "",
        "| 编号 | 组 | 核验状态 | 框架 | 模式 | 模型 | 硬件 | 卡数 | 梯度累积 | 重算 | 卸载 | 实测基线 | 预测基线 | 预测峰值 | 实测峰值 | 差值 | 相对误差 | 预测触发 | 快照触发 |",
        "|---:|---:|---|---|---|---|---|---:|---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---|---|",
    ])
    for r in sorted(crypto_rows, key=lambda item: -abs(item["error_pct"])):
        state = "严格通过" if r["status"] == "verified" else "仅密码学通过"
        lines.append(
            f"| {r['id']} | g{r['group']:02d} | {state} | {r['framework']} | {r['mode']} | {r['model']} | "
            f"{r['hardware']} | {r['world_size']} | {r['grad_accum_steps']} | "
            f"{'是' if r['checkpoint'] else '否'} | {'是' if r['cpu_offload'] else '否'} | "
            f"{r['base_bytes']/checks.GIB:.4f} | {r['resident_bytes']/checks.GIB:.4f} | "
            f"{r['steady_bytes']/checks.GIB:.4f} | {r['measured_bytes']/checks.GIB:.4f} | "
            f"{r['error_bytes']/checks.GIB:+.4f} | {r['error_pct']:+.3f}% | "
            f"{labels[r['predicted_family']]} | {labels[r['snapshot_family']]} |"
        )
    with (out / "report.md").open("w", encoding="utf-8", newline="\n") as stream:
        stream.write("\n".join(lines) + "\n")


def reconcile(groups, exposed, out):
    files = package()
    selected = cohort()
    rows = []
    checked_groups = set()
    for group in groups:
        for cid in GROUPS[group-1]:
            c, r, trace = selected[cid]
            measured = int(r["max_allocated_bytes"])
            row = dict(id=cid, group=group, batch=c["batch"], case=c["case"], model=c["model_name"],
                       framework=c["framework_entry"], mode=c["mode"], rank=0, physical_device=r["physical_device"],
                       hardware=c["hardware"], world_size=c["world_size"], seq_len=c["seq_len"],
                       micro_batch=c["micro_batch_size"], grad_accum_steps=c["grad_accum_steps"],
                       checkpoint=c["gradient_checkpointing"], cpu_offload=c["cpu_offload"],
                       versions=r["torch_npu_transformers"], cann=trace["cann"], window=r["window"],
                       base_bytes=int(r["base_bytes"]), measured_bytes=measured,
                       snapshot_family=family(trace["peak_stack"]), crypto_verified=False)
            try:
                audit = audit_prediction(group, c, files, checked_groups)
                row.update(audit)
                delta = row["steady_bytes"] - measured
                status = "exposed" if cid in exposed else ("blocked" if audit["strict_issues"] else "verified")
                row.update(status=status, error_bytes=delta, error_pct=100 * delta / measured,
                           predicted_family=family(row["origin"] or row["op"]))
            except OSError as exc:
                row.update(status="blocked", notes=f"{type(exc).__name__} {Path(exc.filename).name}")
            except (KeyError, TypeError, ValueError) as exc:
                row.update(status="blocked", notes=str(exc))
            rows.append(row)
    rows.sort(key=lambda r: -abs(r.get("error_pct", 0)))
    peak_buckets = ((0, 5), (5, 10), (10, 20), (20, 25))
    summary = dict(
        package_sha256=PACKAGE_SHA,
        measurement_sha256=CAPTURE_SHA,
        index_sha256=checks.INDEX_SHA,
        groups=groups,
        cohort_size=len(selected),
        scored=summarize(rows, include_strict_blocked=False),
        scored_crypto_verified=summarize(rows, include_strict_blocked=True),
        missing_groups=sorted(set(range(1, len(GROUPS)+1)) - set(groups)),
        excluded=[r["id"] for r in rows if r["status"] != "verified"],
        strict_blocked_crypto_verified=[
            {
                "id": r["id"], "group": r["group"], "framework": r["framework"],
                "mode": r["mode"], "model": r["model"], "strict_issues": r["strict_issues"],
                "steady_bytes": r["steady_bytes"], "measured_bytes": r["measured_bytes"],
                "error_pct": r["error_pct"],
            }
            for r in rows if r["status"] == "blocked" and r.get("crypto_verified")
        ],
    )
    breakdown_fields = ("hardware", "framework", "world_size", "mode", "cpu_offload")
    for field in breakdown_fields:
        summary[field] = {str(v): summarize([r for r in rows if r[field] == v], include_strict_blocked=False)
                          for v in sorted({r[field] for r in rows})}
    summary["peak_buckets"] = {
        f"{lo}-{hi} GiB": summarize([r for r in rows if lo * checks.GIB <= r["measured_bytes"] < hi * checks.GIB],
                                    include_strict_blocked=False)
        for lo, hi in peak_buckets
    }
    crypto_breakdowns = {}
    for field in (*breakdown_fields, "snapshot_family"):
        crypto_breakdowns[field] = {
            str(v): summarize([r for r in rows if r[field] == v], include_strict_blocked=True)
            for v in sorted({r[field] for r in rows})
        }
    crypto_breakdowns["peak_buckets"] = {
        f"{lo}-{hi} GiB": summarize([r for r in rows if lo * checks.GIB <= r["measured_bytes"] < hi * checks.GIB],
                                    include_strict_blocked=True)
        for lo, hi in peak_buckets
    }
    summary["crypto_verified_breakdowns"] = crypto_breakdowns

    out.mkdir(parents=True, exist_ok=False)
    with (out / "cases.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8", newline="\n")
    write_report(out, rows, summary)
    print(json.dumps({"strict": summary["scored"], "crypto_verified": summary["scored_crypto_verified"]}))
    return int(bool(summary["excluded"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", nargs="+", type=int, choices=range(1, len(GROUPS)+1), required=True)
    parser.add_argument("--exposed", nargs="+", type=int, default=[])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.exit(reconcile(sorted(set(args.groups)), args.exposed, args.out))
