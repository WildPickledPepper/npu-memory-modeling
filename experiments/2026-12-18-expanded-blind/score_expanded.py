"""Verify finished R8 groups, keeping the original R7 package and scores intact."""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/2026-12-18-high-peak-blind"))
import score as checks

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
    if "::_matmul_backward::" in op or "::matmul_backward::" in op:
        return "matmul.backward"
    # Keep ordinary softmax and loss log_softmax separate on both sides.
    if category == "other" and ("::_softmax_backward_data::" in op or op.endswith(".softmax.backward")):
        return "softmax.backward"
    return category


def reconcile(groups, exposed, out):
    files = package()
    selected = cohort()
    rows = []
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
                       measured_bytes=measured, snapshot_family=family(trace["peak_stack"]))
            try:
                row.update(checks.prediction(group, c, files))
                delta = row["steady_bytes"] - measured
                row.update(status="exposed" if cid in exposed else "verified", error_bytes=delta,
                           error_pct=100 * delta / measured, predicted_family=family(row["origin"] or row["op"]))
            except OSError as exc:
                row.update(status="blocked", notes=f"{type(exc).__name__} {Path(exc.filename).name}")
            except (KeyError, TypeError, ValueError) as exc:
                row.update(status="blocked", notes=str(exc))
            rows.append(row)
    rows.sort(key=lambda r: -abs(r.get("error_pct", 0)))
    summary = dict(package_sha256=PACKAGE_SHA, measurement_sha256=CAPTURE_SHA, index_sha256=checks.INDEX_SHA,
                   groups=groups, cohort_size=len(selected), scored=checks.stats(rows),
                   missing_groups=sorted(set(range(1, len(GROUPS)+1)) - set(groups)),
                   excluded=[r["id"] for r in rows if r["status"] != "verified"])
    for field in ("hardware", "framework", "world_size", "mode", "cpu_offload"):
        summary[field] = {str(v): checks.stats([r for r in rows if r[field] == v])
                          for v in sorted({r[field] for r in rows})}
    out.mkdir(parents=True, exist_ok=False)
    with (out / "cases.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8", newline="\n")
    print(json.dumps(summary["scored"]))
    return int(bool(summary["excluded"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", nargs="+", type=int, choices=range(1, len(GROUPS)+1), required=True)
    parser.add_argument("--exposed", nargs="+", type=int, default=[])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.exit(reconcile(sorted(set(args.groups)), args.exposed, args.out))
