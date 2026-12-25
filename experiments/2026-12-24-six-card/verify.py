"""Check six-device captures, replay snapshots and export path-free measurement tables."""
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

from sample import CASES

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"src"))
from mempred.snapshot_replay import replay_snapshot


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def collect(root, expanded=False, selected=None):
    if expanded:
        from expand import CASES as cases, MODELS
    else:
        cases, MODELS = CASES, {"A": "Qwen3-0.6B"}
    if selected is not None:
        require(selected and len(set(selected)) == len(selected) and set(selected) <= cases.keys(),
                "Specify distinct cases from this campaign")
        cases = {name: cases[name] for name in selected}
    source = Path(__file__).with_name("expand.py" if expanded else "sample.py")
    script_hash = sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    details, summaries = [], []
    environment, models = set(), {}
    for case, layout in cases.items():
        folder = root/case
        require((folder/"success").read_text().strip() == "done", f"Incomplete job {case}")
        measurements = []
        for rank, physical in enumerate((0, 1, 2, 3, 6, 7)):
            rows = [json.loads(line) for line in (folder/f"rank{rank}.jsonl").read_bytes().splitlines()]
            require([r["step"] for r in rows] == [1, 2, 3], f"Missing step {case}/{rank}")
            snapshot = replay_snapshot(folder/f"rank{rank}.pickle")
            require(snapshot["trace_device"] == rank and 0 < snapshot["event_count"] < (900000 if expanded else 300000)
                    and snapshot["start_allocated_bytes"] == rows[-1]["base_B"]
                    and snapshot["end_allocated_bytes"] == rows[-1]["phases"][-1]["end_B"],
                    f"Snapshot mismatch {case}/{rank}")
            for row in rows:
                require((row["case"], row["rank"], row["local"], row["physical_device"], row["world_size"])
                        == (case, rank, rank, physical, 6), "Rank or device mismatch")
                require(tuple(row[k] for k in ("micro_batch", "sequence", "checkpoint",
                                               "reshard_after_forward", "ga")) == layout
                        and row["global_batch"] == layout[0]*6*layout[-1]
                        and row["source_sha256"] == script_hash, "Workload mismatch")
                require(math.isfinite(row["loss"]) and row["seconds"] > 0, "Invalid step")
                environment.add(tuple(row[k] for k in ("torch", "torch_npu", "transformers",
                                                        "hardware", "dtype", "reduce_dtype")))
                signature = (row["config_sha256"], row["parameters"], row.get("tied"))
                require(row["model"] == MODELS[case[0]] and models.setdefault(row["model"], signature) == signature,
                        "Mixed model configurations")
                phases = row.pop("phases")
                require([p["phase"] for p in phases] == ["forward", "backward"]*row["ga"]+["optimizer","zero_grad"]
                        and all(0 < p["end_B"] <= p["allocated_B"] <= p["reserved_B"] for p in phases),
                        "Invalid phase counters")
                top = max(phases, key=lambda p: p["allocated_B"])
                captured = row["step"] == 3
                require(row["snapshot"] == captured, "Unexpected capture window")
                row.update(peak_B=top["allocated_B"], peak_phase=top["phase"],
                           reserved_peak_B=max(p["reserved_B"] for p in phases),
                           replay_B=snapshot["peak_allocated_bytes"] if captured else None,
                           snapshot_sha256=snapshot["sha256"] if captured else None)
                for phase in ("forward", "backward", "optimizer", "zero_grad"):
                    row[phase+"_B"] = max(p["allocated_B"] for p in phases if p["phase"] == phase)
                details.append(row)
                if captured:
                    measurements.append(row)
        high = max(measurements, key=lambda r: r["peak_B"])
        result = {k: high[k] for k in ("case","micro_batch","sequence","checkpoint","reshard_after_forward",
                                       "ga","global_batch","step","rank","physical_device","peak_phase","peak_B")}
        result["min_rank_peak_B"] = min(r["peak_B"] for r in measurements)
        result["max_reserved_B"] = max(r["reserved_peak_B"] for r in measurements)
        result["max_replay_B"] = max(r["replay_B"] for r in measurements)
        if expanded:
            result["model"] = high["model"]
        summaries.append(result)
    require(len(environment) == 1, "Mixed versions or model")
    return details, summaries


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--expanded", action="store_true")
    parser.add_argument("--cases", nargs="+", help="Explicit subset, all specified cases must be complete")
    args = parser.parse_args()
    details, summaries = collect(args.root, args.expanded, args.cases)
    dest = args.dest
    dest.mkdir(parents=True, exist_ok=False)
    for name, rows in (("steps", details), ("summary", summaries)):
        with (dest/f"{name}.csv").open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(f"{len(summaries)} runs, {len(details)} rank-steps, {sum(r['snapshot'] for r in details)} snapshots")
