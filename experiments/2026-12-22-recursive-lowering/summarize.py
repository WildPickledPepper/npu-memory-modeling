"""Join verified historical scores and separately generated unreviewed drafts."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
import sys


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [int(r["id"]) for r in rows] != list(range(1, 145)):
        raise ValueError("Missing, unordered or duplicate rows")
    return rows


def metrics(rows, key):
    errors = [int(row[key]) - int(row["snapshot_step3_B"]) for row in rows]
    pct = [abs(e)*100/int(row["snapshot_step3_B"]) for e, row in zip(errors, rows)]
    return dict(mape_pct=round(mean(pct), 6), mae_gib=round(mean(map(abs, errors))/2**30, 6),
                median_pct=round(median(pct), 6), within_1=sum(p <= 1 for p in pct),
                over_5=[int(row["id"]) for row, p in zip(rows, pct) if p > 5])


def summarize(dest, root):
    source = json.loads((dest/"source-audit.json").read_bytes())
    rows = read_csv(dest/"comparison.csv")
    drafts = read_csv(dest/"current-draft.csv")
    inventory = read_csv(dest/"branch-rebuild.csv")
    starts, finishes, changes = {}, {}, []
    for row, draft, graph in zip(rows, drafts, inventory, strict=True):
        if (row["purpose"] != "prediction" or row["blockers"] or draft["engine_sha256"] != source["engine_sha256"]
                or any(row[k] != draft[k] for k in ("id", "group", "physical_device", "rank", "cards", "step"))
                or draft["scope"] != "logical_device_allocated_bytes"
                or any(draft[k] != v for k, v in graph.items())):
            raise ValueError(f"Unverified workload for {row['id']}")
        row["current_B"] = draft["draft_B"]
        truth = int(row["snapshot_step3_B"])
        changes.append((abs(int(row["reviewed_B"])-truth) - abs(int(row["baseline_B"])-truth)) / truth)
        group = row["group"]
        if group not in starts:
            starts[group] = json.loads((root/group/"start.json").read_bytes())["time"]
        timing = json.loads((root/group/row["id"]/"timing.json").read_bytes())
        if timing["bundle"] != row["bundle_sha256"] or timing["finished"] < starts[group]:
            raise ValueError("Mismatched timing record")
        finishes.setdefault(group, []).append(timing["finished"])

    def summary(items):
        return dict(count=len(items), automatic=metrics(items, "baseline_B"),
                    reviewed=metrics(items, "reviewed_B"), current_diagnostic=metrics(items, "current_B"))
    groups = {}
    for group in sorted(starts):
        subset = [row for row in rows if row["group"] == group]
        groups[group] = dict(**summary(subset), elapsed_s=round(max(finishes[group])-starts[group], 3),
                             first_completion_s=round(min(finishes[group])-starts[group], 3),
                             helper_s=round(sum(float(r["seconds"]) for r in subset), 3))
    inputs = ["comparison.csv", "current-draft.csv", "diagnostics.csv"]
    best = sorted(range(len(rows)), key=changes.__getitem__)[:2]
    return dict(files={k: sha256((dest/k).read_bytes()).hexdigest() for k in inputs},
                all=summary(rows), groups=groups,
                largest_improvements_by_percentage_points=[int(rows[i]["id"]) for i in best],
                without_largest_two_improvements=summary([r for i, r in enumerate(rows) if i not in best]),
                better=sum(x < 0 for x in changes), worse=sum(x > 0 for x in changes),
                unchanged=changes.count(0), median_prediction_s=median(float(r["predict_s"]) for r in rows),
                median_helper_s=median(float(r["seconds"]) for r in rows),
                wall_s=round(max(max(t) for t in finishes.values())-min(starts.values()), 3),
                reused=sum(int(r["base_reused"]) for r in rows),
                checks=sum(int(r["base_checks"]) for r in rows))


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    report = summarize(dest, Path(sys.argv[2]))
    with (dest/"summary.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(report["all"], report["wall_s"])
