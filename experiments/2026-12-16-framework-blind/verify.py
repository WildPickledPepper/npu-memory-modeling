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
    return delta, peak["op"] if delta else "none"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--measured", type=Path)
    args = parser.parse_args()
    predictions = {c: verify(args.pred / c) for c in ("h16", "h0", "mc", "mi", "fv", "fc")}
    print(json.dumps(predictions, indent=2))
    if args.measured:
        for rank in (0, 1):
            rows = json.loads((args.measured / f"cpu-{rank}.json").read_text(encoding="utf-8"))
            if len(rows) != 12 or {(r["case"], r["step"]) for r in rows} != {
                (c, s) for c in predictions for s in (1, 2)
            }:
                raise ValueError("Incomplete observation matrix")
            for row in rows:
                if row["rank"] != rank or row["extra_bytes"] != predictions[row["case"]][0]:
                    raise ValueError(f"Mismatch: {row}")
        print("24/24 post-backward peak increments matched. Inspect trigger semantics separately.")
