"""Verify per-rank compatibility and report all three disjoint replay cohorts."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys

from replay import ROOT, write


def predictions(folder):
    raw = (folder / "predictions.csv").read_bytes()
    if hashlib.sha256(raw).hexdigest() != (folder / "predictions.sha256").read_text().strip():
        raise ValueError("Sealed prediction table changed")
    return list(csv.DictReader(raw.decode().splitlines()))


def compare(dest, rest, wrappers):
    groups = {"source": predictions(dest), "wrapper": predictions(wrappers),
              "other": [json.loads(path.read_bytes()) for path in rest.glob("*.json")]}
    if [len(v) for v in groups.values()] != [25, 7, 112]:
        raise ValueError("Incomplete prediction cohorts")
    with (ROOT / "evidence/2026-12-21-framework-lifecycle/all.csv").open(encoding="utf-8") as f:
        previous = {int(row["id"]): row for row in csv.DictReader(f)}
    output = []
    for cohort, rows in groups.items():
        for row in rows:
            i = int(row["id"])
            old = previous.pop(i)
            device = row.get("physical_device", row.get("device"))
            if int(old["physical_device"]) != int(device) or int(row["rank"]) != 0 or old["rank"] != "0":
                raise ValueError(f"Device or rank changed on {i}")
            if int(row.get("cards", 4)) != int(old["cards"]):
                raise ValueError(f"Card count changed on {i}")
            steady, measured = int(row["steady_B"]), int(old["snapshot_B"])
            if cohort != "source" and steady != int(old["steady_B"]):
                raise ValueError(f"Unrelated steady peak changed on {i}")
            output.append(dict(id=i, cohort=cohort, cards=old["cards"], rank=0, physical_device=device,
                               step=row["step"], previous_step=old["step"], previous_B=old["steady_B"],
                               steady_B=steady, snapshot_step3_B=measured,
                               error_pct=round(100 * (steady / measured - 1), 6)))
    if previous or sorted(r["id"] for r in output) != list(range(1, 145)):
        raise ValueError("Incomplete comparison")
    write(dest / "all.csv", sorted(output, key=lambda r: r["id"]))
    for name, sub in [("all", output), ("four", [r for r in output if r["cards"] == "4"])]:
        errors = [abs(r["error_pct"]) for r in sub]
        print(name, len(errors), "MAPE", mean(errors), "max", max(errors), "within5", sum(x <= 5 for x in errors))


if __name__ == "__main__":
    compare(*map(Path, sys.argv[1:]))
