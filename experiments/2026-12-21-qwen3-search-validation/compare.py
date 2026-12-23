"""Score complete measured cases against a sealed forecast. Never score an OOM as a peak."""
import argparse
import json
from itertools import combinations
from pathlib import Path
from statistics import mean

from bench import DATA, job_for, read, sha, write


def load_forecast(folder):
    path = folder / "forecast.json"
    if sha(path) != read(folder / "seal.json")["forecast_sha256"]:
        raise ValueError("Forecast digest mismatch")
    return read(path)


def score_case(folder, spec, prediction):
    name = prediction["id"]
    directory = folder / name
    if prediction["job_sha256"] != spec["jobs"][name]:
        raise ValueError(f"Job changed for {name}")
    job_for(spec, name)
    rows = []
    environment = set()
    errors = []
    for rank in range(spec["cards"]):
        path = directory / f"rank-{rank}.jsonl"
        if not path.exists():
            errors.append("missing_rank")
            continue
        events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        for e in events:
            if (e["job_sha256"] != prediction["job_sha256"] or e["id"] != name
                    or e["rank"] != rank or e["device_index"] != rank or e["local_rank"] != rank):
                raise ValueError(f"Wrong job, rank or local device in {path}")
        statuses = [e["status"] for e in events]
        if "oom" in statuses:
            errors.append("oom")
            continue
        if statuses != ["ready"] + ["sample"] * spec["steps"] + ["complete"]:
            errors.append("incomplete")
            continue
        samples = events[1:-1]
        if [e["step"] for e in samples] != list(range(1, spec["steps"] + 1)):
            raise ValueError(f"Wrong step sequence in {path}")
        for event in samples:
            environment.add(tuple(event[k] for k in ("device_name", "torch", "torch_npu", "transformers", "cann")))
            for key in ("peak_allocated_bytes", "peak_reserved_bytes"):
                if type(event[key]) is not int or event[key] <= 0:
                    raise ValueError(f"Invalid {key} in {path}")
        peaks = [e["peak_allocated_bytes"] for e in samples]
        rows.append(dict(rank=rank, allocated_by_step=peaks,
                         reserved_by_step=[e["peak_reserved_bytes"] for e in samples],
                         measured_bytes=max(peaks), predicted_bytes=prediction["rank_peaks"][rank],
                         first_error_bytes=prediction["rank_first_bytes"][rank] - peaks[0],
                         last_error_bytes=prediction["rank_last_bytes"][rank] - peaks[-1]))
    if not (directory / "exit.json").exists() or read(directory / "exit.json")["returncode"] != 0:
        errors.append("launch_failure")
    if errors:
        return dict(id=name, status="oom" if "oom" in errors else "incomplete", issues=sorted(set(errors)))
    if len(environment) != 1:
        raise ValueError("Inconsistent devices or versions across ranks")
    worst = max(rows, key=lambda row: row["measured_bytes"])
    actual = worst["measured_bytes"]
    predicted = prediction["peak_bytes"]
    return dict(id=name, status="ok", measured_bytes=actual, measured_rank=worst["rank"],
                environment=list(environment.pop()), predicted_rank=prediction["worst_rank"],
                predicted_bytes=predicted, signed_error_pct=100 * (predicted / actual - 1), ranks=rows)


def compare(folders):
    forecast = load_forecast(DATA)
    suite = DATA / "suite.json"
    spec = read(suite)
    if spec["forecast_sha256"] != sha(DATA / "forecast.json"):
        raise ValueError("Wrong prediction batch")
    cases = {p["id"]: p for p in forecast["cases"]}
    results = {}
    identity = None
    for folder in folders:
        run = read(folder / "run.json")
        if run["suite_sha256"] != sha(suite):
            raise ValueError("Wrong measurement suite")
        inputs = [run[k] for k in ("config_sha256", "index_sha256", "tokens_sha256")]
        if identity is not None and inputs != identity:
            raise ValueError("Different input data or weight metadata. Compare separately.")
        identity = inputs
        for name in run["cases"]:
            if name in results or name not in cases:
                raise ValueError(f"Duplicate or unknown case {name}")
            results[name] = score_case(folder, spec, cases[name])
    ok = [v for v in results.values() if v["status"] == "ok"]
    if len({tuple(r["environment"]) for r in ok}) > 1:
        raise ValueError("Different runtime versions or devices. Compare separately.")
    report = dict(cases=results, successful=len(ok), unrequested=sorted(set(cases) - set(results)),
                  missing_scores=sorted(set(cases) - {r["id"] for r in ok}),
                  forecast_sha256=spec["forecast_sha256"])
    if ok:
        report["mape_pct"] = mean(abs(r["signed_error_pct"]) for r in ok)
        report["measured_best"] = min(ok, key=lambda r: r["measured_bytes"])["id"]
        report["predicted_best_among_completed"] = [r["id"] for r in ok if
                                                    r["predicted_bytes"] == min(v["predicted_bytes"] for v in ok)]
        comparisons = dict(matches=0, reversed=0, ties=0)
        for a, b in combinations(ok, 2):
            relation = (a["predicted_bytes"] - b["predicted_bytes"]) * (a["measured_bytes"] - b["measured_bytes"])
            comparisons["matches" if relation > 0 else "reversed" if relation < 0 else "ties"] += 1
        report["pairwise"] = comparisons
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.runs)
    write(args.out, report)
    print("Complete cases", report["successful"], "without scores", report["missing_scores"])
    if report["successful"]:
        print("Measured minimum among completed cases", report["measured_best"], "MAPE %", report["mape_pct"])
