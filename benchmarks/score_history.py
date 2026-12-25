"""Score a frozen CSV of per-rank step-3 peak predictions. No prediction engine required."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median


ROOT = Path(__file__).resolve().parent / "history"
FIELDS = ["case_id", "rank", "physical_device", "step", "metric", "peak_bytes"]


def read_peaks(path):
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"Expected CSV header {','.join(FIELDS)}")
        for line, row in enumerate(reader, 2):
            if None in row or not all(row.values()):
                raise ValueError(f"Invalid field count or missing value at line {line}")
            key = (row["case_id"], int(row["rank"]), int(row["physical_device"]), int(row["step"]), row["metric"])
            value = int(row["peak_bytes"])
            if key in rows or value <= 0:
                raise ValueError(f"Duplicate key or nonpositive peak at line {line}: {key}")
            rows[key] = value
    if not rows:
        raise ValueError("Empty results")
    return rows


def score(predicted, measured):
    extra = predicted.keys() - measured.keys()
    if extra:
        raise ValueError(f"Unknown case, rank, device, step or metric: {min(extra)}")
    result = {}
    for metric in sorted({k[-1] for k in measured}):
        keys = [k for k in measured if k[-1] == metric]
        matched = [k for k in keys if k in predicted]
        group = result[metric] = dict(expected=len(keys), scored=len(matched),
                                      missing=[f"{k[0]}/{k[1]}" for k in keys if k not in predicted])
        if matched:
            errors = [abs(predicted[k] - measured[k]) for k in matched]
            pct = [100 * error / measured[k] for k, error in zip(matched, errors)]
            group.update(mae_MiB=mean(errors) / 2**20, median_MiB=median(errors) / 2**20,
                         max_MiB=max(errors) / 2**20, mape_pct=mean(pct), max_pct=max(pct),
                         underestimated=sum(predicted[k] < measured[k] for k in matched))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--allow-partial", action="store_true", help="Allow missing ranks and list them in the report")
    args = parser.parse_args()
    truth = ROOT / "peaks.csv"
    try:
        if args.predictions.samefile(truth):
            parser.error("Supply a separate file of predictions")
        predicted = read_peaks(args.predictions)
        result = score(predicted, read_peaks(truth))
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    if not args.allow_partial and any(v["missing"] for v in result.values()):
        parser.error("Incomplete predictions. Use --allow-partial for a subset.")


if __name__ == "__main__":
    main()
