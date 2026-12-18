"""Reconcile completed, sealed runs only. Never import the training code."""
import argparse
import ast
import csv
import hashlib
import json
import statistics
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "outputs/pre-run-inputs-144"
RUNS = ROOT / "outputs/skill-eval-r7"
PACKAGE = ROOT / "outputs/npu-memory-modeling-clean.zip"
PACKAGE_SHA = "ab9cfdcb99728680f8a8667482a5979fa7c4e8f9d0bc6e08357156e992ee1f73"
MEASUREMENTS = ROOT / "evidence/2026-12-17-cann-impact/replay.csv"
MEASUREMENT_SHA = "312d9edd9998ebc2eebf0cd89cc7cdbf3899462d6c91abf4ee15d2a3cee149a1"
INDEX_SHA = "a3c4a9c832d62d4bdc9d7386953bf0561637fb570e975b2d2cb8f419c00a0a42"
GIB = 1 << 30
GROUPS = [[121], [123], [111], [113], [16, 17], [19, 22], [112, 45],
          [114, 116], [117, 119, 120], [5, 6, 7, 8, 9, 10],
          [77, 78, 79, 80, 81, 82], [28, 47, 49, 50], [61, 74]]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def cohort():
    require(sha(MEASUREMENTS) == MEASUREMENT_SHA, "measurement table changed")
    require(sha(INPUT / "index/cases_144.json") == INDEX_SHA, "input index changed")
    cases = read(INPUT / "index/cases_144.json")
    index = {(c["batch"], c["case"]): c for c in cases}
    require(len(index) == len(cases), "duplicate input key")
    selected = {}
    with MEASUREMENTS.open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            if int(r["rank"]) or int(r["measured_bytes"]) < 25 * GIB:
                continue
            c = index[r["batch"], r["case"]]
            require(c["id"] not in selected, "duplicate measurement")
            require(int(r["physical_device"]) == c["physical_device_ids"][0]
                    and int(r["world_size"]) == c["world_size"]
                    and int(r["sequence"]) == c["seq_len"]
                    and r["hardware"] == c["hardware"], "measurement metadata mismatch")
            selected[c["id"]] = c, r
    require(sorted(selected) == sorted(i for group in GROUPS for i in group), "cohort changed")
    return selected


def package():
    require(sha(PACKAGE) == PACKAGE_SHA, "package changed")
    with zipfile.ZipFile(PACKAGE) as archive:
        files = {name: hashlib.sha256(archive.read(name)).hexdigest()
                 for name in archive.namelist() if not name.endswith("/")}
    sys.path.insert(0, str(PACKAGE / "src"))
    return files


def verify(directory, engine):
    seal = read(directory / "seal.json")
    bundle = seal.pop("bundle_sha256")
    canonical = json.dumps(seal, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    require(hashlib.sha256(canonical).hexdigest() == bundle, "invalid bundle")
    require(seal["purpose"] == "prediction" and seal["schema_version"] == "mempred-seal-v3",
            "invalid seal type")
    require(seal["engine_source_sha256"] == engine, "engine changed")
    artifacts = seal["artifacts_sha256"]
    require(set(artifacts) == {"prediction_summary.json", "event_table.csv",
                               "event_table.md", "curve_report.html"}, "invalid artifact list")
    for name, expected in artifacts.items():
        require(sha(directory / name) == expected, "invalid digest " + name)
    result = read(directory / "prediction_summary.json")
    peak = result["steady_peak"]
    require(result["metric_scope"] == "logical_device_allocated_bytes", "wrong metric")
    require(peak["peak_bytes"] == seal["steady_peak_bytes"] == peak["reconciled_live_bytes"]
            and peak["op"] == seal["steady_peak_op"] and peak["phase"] == seal["steady_peak_phase"]
            and seal["resident_steady_bytes"] == result["static_ledger"]["resident_steady_bytes"],
            "inconsistent peak")
    return result, seal, bundle


def copy_origin(peak, sources):
    """Resolve the function enclosing a copy temporary from its sealed allocation site."""
    if not peak["op"].startswith("copy_temp."):
        return ""
    for block in peak["top_live_blocks"]:
        if block["born_event"] != peak["event_id"] or block["name"] != peak["op"]:
            continue
        parts = (block.get("allocation_note") or "").rsplit(":", 2)
        if len(parts) != 3 or not parts[1].isdigit() or parts[0] not in sources:
            continue
        name, line, _ = parts
        tree = ast.parse((INPUT / name).read_bytes())
        owners = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                  and n.lineno <= int(line) <= n.end_lineno]
        if owners:
            owner = max(owners, key=lambda n: n.lineno)
            return f"{Path(name).name}:{owner.name}:{line}"
    return ""


def prediction(group, c, files):
    from mempred.ir import ModelGraphSpec
    from mempred.framework_spec import _digest

    directory = RUNS / f"g{group:02}"
    for name, expected in files.items():
        require(sha(directory / name) == expected, "changed package file " + name)
    engine = {name.removeprefix("src/mempred/"): digest for name, digest in files.items()
              if name.startswith("src/mempred/") and name.endswith(".py")}
    work = directory / "work" / str(c["id"])
    result, seal, bundle = verify(work / "prediction", engine)
    plan = result["plan_summary"]
    peak = result["steady_peak"]
    for data in (result, plan, seal):
        require(data["rank"] == 0 and int(data["device_id"]) == c["physical_device_ids"][0],
                "rank or device mismatch")
    require(peak["step"] == plan["num_steps"] >= 2, "wrong steady step")
    for key in ("world_size", "grad_accum_steps"):
        require(plan[key] == c[key], key + " mismatch")
    profile = result["framework_profile"]
    if seal["framework_spec_sha256"]:
        require(_digest(profile["framework_spec"]) == seal["framework_spec_sha256"],
                "framework spec digest mismatch")
    facts = profile["facts"]["files"]
    for name in ("index/cases_144.json", c["resolved_config_path"], c["train_script_path"],
                 "04_env_specs/env_profiles.json"):
        require(name in facts, "missing input " + name)
    for name, expected in facts.items():
        path = (INPUT / name).resolve()
        require(path.is_relative_to(INPUT.resolve()), "unexpected input location")
        require(sha(path) == expected, "input mismatch " + name)
    graph = ModelGraphSpec.from_json(work / "graph.json")
    require(_digest(graph.to_dict()) == seal["model_graph_sha256"], "graph digest mismatch")
    notes = []
    for key, expected in (("B", c["micro_batch_size"]), ("S", c["seq_len"])):
        if key not in graph.dims:
            notes.append("check " + key)
        else:
            require(graph.dims[key] == expected, key + " mismatch")
    if any(b.checkpoint for b in graph.blocks) != c["gradient_checkpointing"]:
        notes.append("check checkpoint")
    if plan["cpu_offload_params"] != c["cpu_offload"]:
        notes.append("check offload")
    if plan["optimizer"] != c["optimizer_summary"]:
        notes.append("check optimizer")
    return dict(steady_bytes=peak["peak_bytes"], resident_bytes=seal["resident_steady_bytes"],
                cold_bytes=result["cold_peak"]["peak_bytes"], step=peak["step"],
                phase=peak["phase"], op=peak["op"], origin=copy_origin(peak, facts),
                profile=plan["framework_profile"],
                assumptions=seal["assumption_count"], notes=", ".join(notes),
                summary_sha256=seal["artifacts_sha256"]["prediction_summary.json"],
                bundle_sha256=bundle)


def family(op):
    op = op.lower()
    if "_multi_tensor_adam" in op or "adamw" in op or "adam._foreach" in op:
        return "AdamW"
    if "log_softmax" in op and "backward" in op:
        return "log_softmax.backward"
    if "embedding" in op and "backward" in op:
        return "embedding.backward"
    if any(k in op for k in ("foreach_reduce", "chunk_cat", "expert_reduce", "reduce_scatter")):
        return "gradient reduction"
    return "other"


def stats(rows):
    ok = [r for r in rows if r["status"] == "verified"]
    if not ok:
        return dict(total=len(rows), verified=0)
    errors = [abs(r["error_pct"]) for r in ok]
    return dict(total=len(rows), verified=len(ok), mape_pct=statistics.mean(errors),
                median_ape_pct=statistics.median(errors), max_ape_pct=max(errors),
                within_1pct=sum(e <= 1 for e in errors), within_2pct=sum(e <= 2 for e in errors),
                within_5pct=sum(e <= 5 for e in errors), within_10pct=sum(e <= 10 for e in errors),
                underestimated=sum(r["error_bytes"] < 0 for r in ok),
                mean_bias_gib=statistics.mean(r["error_bytes"] for r in ok) / GIB,
                mae_gib=statistics.mean(abs(r["error_bytes"]) for r in ok) / GIB,
                worst_shortfall_gib=max(0, -min(r["error_bytes"] for r in ok)) / GIB,
                same_family=sum(r["predicted_family"] == r["snapshot_family"] != "other" for r in ok))


def write_report(out, rows, summary):
    ok = sorted((r for r in rows if r["status"] == "verified"), key=lambda r: -abs(r["error_pct"]))
    missing = sorted({i for group in GROUPS for i in group} - {r["id"] for r in ok})
    s = summary["scored"]
    lines = ["# 高峰值盲测逐例对账", "",
             f"共选取 {summary['cohort_size']} 例，本表纳入 {len(ok)} 例。"]
    if missing:
        lines.append("未计入的编号为 " + "、".join(map(str, missing)) + "。")
    if ok:
        lines.extend(["", f"平均绝对百分比误差 **{s['mape_pct']:.3f}%**，中位数 {s['median_ape_pct']:.3f}%。"
                      f"平均绝对误差 {s['mae_gib']:.3f} GiB。"
                      f"{s['within_1pct']} 例误差在 1% 内，{s['within_2pct']} 例在 2% 内。"
                      f"{s['underestimated']} 例低估，{sum(r['error_bytes'] > 0 for r in ok)} 例高估。"
                      f"{s['same_family']} 例预测触发类别与快照回放一致。"])
    lines.extend(["", "按绝对百分比误差从大到小排列。每行取 910B2 的 rank 0，"
                  "比较最后一个模拟步骤与实测第 3 步的单卡稳态 allocated 峰值。"
                  "差值为预测减实测，百分比以实测为分母。容量单位为 GiB，按原始字节计算误差。"
                  "卡列为物理设备号，S 为序列长度，重算指梯度检查点。",
                  "", "| 编号 | 模型与层数 | 卡 | S | 重算 | 预测 | 实测 | 差值 | 相对误差 | 预测触发 | 快照触发 |",
                  "|---:|---|---:|---:|:---:|---:|---:|---:|---:|---|---|"])
    labels = {"AdamW": "AdamW", "gradient reduction": "梯度归约", "embedding.backward": "嵌入反向",
              "log_softmax.backward": "log_softmax 反向", "other": "其他"}
    for r in ok:
        lines.append(f"| {r['id']} | {r['model']} | {r['physical_device']} | {r['seq_len']} | "
                     f"{'是' if r['checkpoint'] else '否'} | {r['steady_bytes']/GIB:.4f} | "
                     f"{r['measured_bytes']/GIB:.4f} | {r['error_bytes']/GIB:+.4f} | "
                     f"{r['error_pct']:+.3f}% | {labels[r['predicted_family']]} | {labels[r['snapshot_family']]} |")
    lines.extend(["", "快照调用栈用于判别触发类别，不能证明每项分配都已正确建模。"
                  "多组配置共享同一模型，统计按配置等权。"
                  "见[逐例字节数、版本与摘要](cases.csv)和[分组统计](summary.json)。"])
    with (out / "report.md").open("w", encoding="utf-8", newline="\n") as stream:
        stream.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", type=int, nargs="+", choices=range(1, len(GROUPS)+1),
                        required=True, help="Only include groups that have finished.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exposed", type=int, nargs="+", default=[],
                        help="IDs exposed to historical results, retained but excluded from statistics")
    args = parser.parse_args()
    selected, files = cohort(), package()
    rows = []
    for group in sorted(set(args.groups)):
        for cid in GROUPS[group-1]:
            c, r = selected[cid]
            measured = int(r["measured_bytes"])
            row = dict(id=cid, group=group, batch=r["batch"], case=r["case"], model=r["model"],
                       mode=c["mode"], rank=0, physical_device=r["physical_device"],
                       hardware=r["hardware"], world_size=c["world_size"], seq_len=c["seq_len"],
                       checkpoint=c["gradient_checkpointing"], versions=r["torch_npu_transformers"],
                       cann=r["cann"], measured_bytes=measured, snapshot_family=family(r["peak_stack"]))
            try:
                row.update(prediction(group, c, files))
                delta = row["steady_bytes"] - measured
                row.update(status="verified", error_bytes=delta, error_pct=100 * delta / measured,
                           predicted_family=family(row["origin"] or row["op"]))
                if cid in args.exposed:
                    row["status"] = "exposed"
            except OSError as exc:
                row.update(status="blocked", notes=f"{type(exc).__name__} {Path(exc.filename).name}")
            except (KeyError, TypeError, ValueError) as exc:
                row.update(status="blocked", notes=str(exc))
            rows.append(row)
    rows.sort(key=lambda r: -r["measured_bytes"])
    summary = {"package_sha256": PACKAGE_SHA, "measurement_sha256": MEASUREMENT_SHA,
               "index_sha256": INDEX_SHA,
               "groups": sorted(set(args.groups)), "cohort_size": len(selected), "scored": stats(rows)}
    for lo, hi in [(25, 30), (30, 40), (40, float("inf"))]:
        summary[f"{lo}-{hi} GiB"] = stats([r for r in rows if lo*GIB <= r["measured_bytes"] < hi*GIB])
    for name in sorted({r["snapshot_family"] for r in rows}):
        summary[name] = stats([r for r in rows if r["snapshot_family"] == name])
    summary["non_optimizer"] = stats([r for r in rows if r["snapshot_family"] != "AdamW"])
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "cases.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (args.out / "summary.json").open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
    write_report(args.out, rows, summary)
    print(json.dumps(summary["scored"]))
    return int(any(r["status"] != "verified" for r in rows))


if __name__ == "__main__":
    sys.exit(main())
