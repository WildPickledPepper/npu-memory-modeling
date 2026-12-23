"""Summarize a complete R12 comparison, including paired changes and low estimates."""
import csv
from pathlib import Path
from statistics import mean, median
import sys


GIB = 2**30


def delta(row, method="reviewed"):
    return int(row[method + "_B"]) - int(row["snapshot_step3_B"])


def describe(label, rows, method="reviewed"):
    errors = [delta(r, method) for r in rows]
    percentages = [100 * abs(e) / int(r["snapshot_step3_B"]) for e, r in zip(errors, rows)]
    worst = min(range(len(rows)), key=errors.__getitem__)
    return dict(scope=label, method=method, n=len(rows),
                mae_GiB=round(mean(map(abs, errors)) / GIB, 6),
                mape_pct=round(mean(percentages), 6),
                within_5pct=sum(e <= 5 for e in percentages),
                within_1GiB=sum(abs(e) <= GIB for e in errors),
                underestimates=sum(e < 0 for e in errors),
                max_under_GiB=round(max(0, -errors[worst]) / GIB, 6),
                max_under_id=rows[worst]["id"] if errors[worst] < 0 else "",
                median_seconds=round(median(float(r["seconds"]) for r in rows), 4)
                if method == "reviewed" else "")


def summarize(rows):
    if sorted(int(r["id"]) for r in rows) != list(range(1, 145)):
        raise ValueError("Expected all 144 unique cases")
    if any(int(r["rank"]) != 0 or int(r["step"]) != 3 or int(r["snapshot_step3_B"]) <= 0
           for r in rows):
        raise ValueError("Invalid comparison scope")
    paired = [r for r in rows if r["baseline_B"]]
    yield describe("all", rows)
    for field in ("cards", "framework", "family", "status"):
        for value in sorted({r[field] for r in rows}):
            yield describe(f"{field}={value}", [r for r in rows if r[field] == value])
    for label, subset in (("paired", paired), ("paired_g04", [r for r in paired if r["group"] == "g04"]),
                          ("paired_others", [r for r in paired if r["group"] != "g04"])):
        for method in ("baseline", "reviewed"):
            yield describe(label, subset, method)
        changes = [abs(delta(r)) - abs(delta(r, "baseline")) for r in subset]
        print(label, "improved", sum(d < 0 for d in changes), "worse", sum(d > 0 for d in changes),
              "unchanged", changes.count(0))


if __name__ == "__main__":
    with Path(sys.argv[1]).open(encoding="utf-8-sig", newline="") as f:
        stats = list(summarize(list(csv.DictReader(f))))
    with Path(sys.argv[2]).open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=stats[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(stats)
