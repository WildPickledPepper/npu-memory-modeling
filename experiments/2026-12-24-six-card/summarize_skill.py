"""Compare only matching rank/step records and retain the complete set of ties."""
import csv
from pathlib import Path
from statistics import mean, median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"src"))
from mempred.snapshot_replay import SafeSnapshotUnpickler, replay_snapshot, _format_stack


def peak_event(path, row):
    ref = replay_snapshot(path, int(row["rank"]))
    if ref["peak_allocated_bytes"] != int(row["snapshot_B"]):
        raise ValueError("Unexpected replay peak")
    with path.open("rb") as stream:
        trace = SafeSnapshotUnpickler(stream).load()["device_traces"][ref["trace_device"]]
    i = ref["peak_event_index"]
    event = trace[i]
    following = trace[i+1] if i+1 < len(trace) else {}
    immediate = (event["action"] == "alloc" and following.get("action") == "free_requested"
                 and following["addr"] == event["addr"] and following["size"] == event["size"])
    stack = _format_stack(event).split(" > ")[0]
    return stack, event["size"] if immediate else None


def summarize(directory, raw):
    rows = []
    for group in "ABC":
        with (directory/f"{group}.csv").open(encoding="utf-8") as stream:
            rows.extend(csv.DictReader(stream))
    if len(rows) != 90 or len({(r["case"], r["rank"]) for r in rows}) != 90:
        raise ValueError("Missing or duplicate predictions")
    summary = []
    for case in sorted({r["case"] for r in rows}):
        subset = sorted((r for r in rows if r["case"] == case), key=lambda r: int(r["rank"]))
        if [int(r["rank"]) for r in subset] != list(range(6)):
            raise ValueError("Incomplete rank set")
        folder = raw/("six-card" if case.startswith("A") else "six-card-extended")/case
        events = [peak_event(folder/f"rank{r['rank']}.pickle", r) for r in subset]
        r0 = subset[0]
        result = {k: r0[k] for k in ("case", "step", "purpose", "predicted_B", "snapshot_B",
                                      "counter_B", "snapshot_error_pct", "counter_error_pct", "trigger")}
        result.update(peak_stack=events[0][0], immediate_free_B=events[0][1],
                      matching_peak_events=sum(e == events[0] for e in events))
        for name in ("predicted", "snapshot", "counter"):
            values = [int(r[name+"_B"]) for r in subset]
            result[name+"_max_ranks"] = "|".join(str(i) for i, v in enumerate(values) if v == max(values))
            result[name+"_spread_B"] = max(values)-min(values)
        summary.append(result)
    for group in ("A", "B", "C", ""):
        for rank_zero in (True, False):
            sample = [r for r in rows if r["case"].startswith(group)
                      and (not rank_zero or r["purpose"] == "prediction")]
            errors = [abs(float(r["snapshot_error_pct"])) for r in sample]
            print(group or "all", "rank0" if rank_zero else "all ranks", len(sample),
                  "MAPE", mean(errors), "median", median(errors), ">5%", sum(e > 5 for e in errors))
    return summary


if __name__ == "__main__":
    records = summarize(Path(sys.argv[1]), Path(sys.argv[2]))
    with Path(sys.argv[3]).open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
