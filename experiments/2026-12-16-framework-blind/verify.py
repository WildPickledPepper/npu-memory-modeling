"""Verify sealed predictions before collecting measurements; never import the trainer."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify(folder):
    seal = json.loads((folder / "seal.json").read_text(encoding="utf-8"))
    signature = seal.pop("bundle_sha256")
    if signature != digest(json.dumps(seal, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()):
        raise ValueError(f"Invalid seal: {folder.name}")
    for name in ("prediction_summary.json", "event_table.csv", "event_table.md", "curve_report.html"):
        if digest((folder / name).read_bytes()) != seal["artifacts_sha256"][name]:
            raise ValueError(f"Changed artifact: {folder.name}/{name}")
    package = Path(__file__).resolve().parents[2] / "src" / "mempred"
    if {p.relative_to(package).as_posix(): digest(p.read_bytes()) for p in package.rglob("*.py")} != seal["engine_source_sha256"]:
        raise ValueError("Different prediction engine revision")
    summary = json.loads((folder / "prediction_summary.json").read_text(encoding="utf-8"))
    profile = summary["framework_profile"]
    if digest(json.dumps(profile["framework_spec"], sort_keys=True, separators=(",", ":")).encode()) != seal["framework_spec_sha256"]:
        raise ValueError("Different framework program")
    if profile["audit"]["mode"] != "evidence_checked":
        raise ValueError("Expected evidence-checked program")
    with (folder / "event_table.csv").open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["phase"] == "backward" and r["step"] == "2"]
    last_model = max(i for i, r in enumerate(rows) if r["source"] == "in_graph")
    entry = int(rows[last_model]["after_bytes"])
    events = rows[last_model + 1:]
    peak = max(events, key=lambda r: int(r["peak_bytes"]))
    delta = int(peak["peak_bytes"]) - entry
    if int(events[-1]["after_bytes"]) != entry:
        raise ValueError(f"Unexpected net growth in {folder.name}")
    return {
        "extra_bytes": delta, "trigger": peak["op"] if delta else "none",
        "steps": [(summary[k]["peak_bytes"], summary[k]["op"], summary[k]["source"], summary[k]["phase"])
                  for k in ("cold_peak", "steady_peak")],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--measured", type=Path)
    args = parser.parse_args()
    predictions = {c: verify(args.pred / c) for c in ("h16", "h0", "mc", "mi", "fv", "fc")}
    print(json.dumps(predictions, indent=2))
    if args.measured:
        errors = []
        stage_hits = 0
        for rank in (0, 1):
            rows = json.loads((args.measured / f"cpu-{rank}.json").read_text(encoding="utf-8"))
            if len(rows) != 12 or {(r["case"], r["step"]) for r in rows} != {
                (c, s) for c in predictions for s in (1, 2)
            }:
                raise ValueError("Incomplete observation matrix")
            for row in rows:
                pred = predictions[row["case"]]
                if row["rank"] != rank or row["extra_bytes"] != pred["extra_bytes"]:
                    raise ValueError(f"Mismatch: {row}")
                expected, op, source, stage = pred["steps"][row["step"] - 1]
                actual = row["step_peak_bytes"]
                if actual != sum(size for _, size in row["peak_live"]) or actual != max(row["stage_peaks"].values()):
                    raise ValueError(f"Inconsistent step observation: {row}")
                # This harness has one gradient hook, immediately after the linear backward.
                if stage == "backward" and source == "off_graph" and op == pred["trigger"]:
                    stage = "post_backward"
                stage_hits += stage == row["peak_stage"]
                error = (expected - actual) / actual * 100
                errors.append(abs(error))
                print(row["case"], rank, row["step"], expected, actual, f"{error:+.6f}%", op, row["step_trigger"])
        print("24/24 post-backward peak increments matched. Inspect trigger semantics separately.")
        print(f"Whole-step MAPE={sum(errors)/len(errors):.6f}% max={max(errors):.6f}% "
              f"exact={errors.count(0)}/{len(errors)} stage_hits={stage_hits}/{len(errors)}")
