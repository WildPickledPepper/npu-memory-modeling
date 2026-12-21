"""Check the unchanged replay cohort and combine it with the separately sealed wrapper study."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys

from replay import ROOT, write


def compare(replays, wrappers):
    raw = (wrappers / "predictions.csv").read_bytes()
    if sha256(raw).hexdigest() != (wrappers / "predictions.sha256").read_text().strip():
        raise ValueError("Wrapper predictions changed")
    updated = {row["id"]: row for row in csv.DictReader(raw.decode().splitlines())}
    with (ROOT / "evidence/2026-12-21-prediction-consistency/cases.csv").open(encoding="utf-8") as f:
        baseline = list(csv.DictReader(f))
    if sorted(int(row["id"]) for row in baseline) != list(range(1, 145)):
        raise ValueError("Expected 144 separate baselines")
    rows = []
    for old in baseline:
        i = old["id"]
        if old["mode"] == "replay":
            row = json.loads((replays / f"{i}.json").read_bytes())
            for key, value in row.items():
                if ("" if value is None else str(value)) != old[key]:
                    raise ValueError(f"Unexpected change in {i} {key}")
        else:
            row = updated.pop(i)
            if (row["rank"], row["device"], row["step"]) != (old["rank"], old["physical_device"], old["step"]):
                raise ValueError(f"Wrong measurement window on {i}")
        actual = int(old["snapshot_step3_B"])
        rows.append(dict(id=i, mode=old["mode"], cards=old["cards"], rank=old["rank"],
                         physical_device=old["physical_device"], step=old["step"], previous_B=old["steady_B"],
                         steady_B=row["steady_B"], snapshot_B=actual,
                         error_pct=round(100 * (int(row["steady_B"]) / actual - 1), 6)))
    if updated:
        raise ValueError("Extra wrapper results")
    write(wrappers / "all.csv", rows)
    for name, subset in [("all", rows), ("four", [r for r in rows if r["cards"] == "4"])]:
        errors = [abs(r["error_pct"]) for r in subset]
        print(name, len(subset), "MAPE", mean(errors), "max", max(errors), "within 5%", sum(v <= 5 for v in errors))


if __name__ == "__main__":
    compare(*map(Path, sys.argv[1:]))
