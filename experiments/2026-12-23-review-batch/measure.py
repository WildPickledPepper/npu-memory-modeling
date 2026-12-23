"""Measure preparation and unchanged resume without answering or scoring any case."""
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from mempred.review_batch import _engine, _read, review_batch


def measure(inputs, root, output, evidence):
    output.mkdir(parents=True)
    results = []
    cases = []
    version = _engine()
    for path in sorted(inputs.glob("g*.json")):
        job = _read(path)
        dest = output / path.stem
        start = perf_counter()
        first = review_batch(job, root, dest)
        cold = perf_counter() - start
        failures = {k: v.get("error") for k, v in first["cases"].items() if v["status"] != "base"}
        if failures:
            raise ValueError(failures)
        start = perf_counter()
        again = review_batch(job, root, dest)
        warm = perf_counter() - start
        if again != first or list(dest.glob("cases/*/prediction")) or first["answered"]:
            raise ValueError("Unexpected decisions, prediction or changed queue")
        cases.extend(int(k) for k in first["cases"])
        questions = first["questions"]
        total = sum(len(q["targets"]) for q in questions.values())
        row = dict(group=path.stem, cases=len(job["cases"]), checks=total, questions=len(questions),
                   shared=total-len(questions), evidence_files=len(_read(dest/"evidence.json")),
                   cold_s=round(cold, 4), resume_s=round(warm, 4), engine_sha256=version)
        if version != _engine():
            raise ValueError("Engine changed during the run")
        print(path.stem, total, len(questions), row["cold_s"], row["resume_s"], flush=True)
        results.append(row)
    if sorted(cases) != list(range(1, 145)):
        raise ValueError("Incomplete or duplicate case IDs")
    evidence.parent.mkdir(exist_ok=True, parents=True)
    with evidence.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    measure(*(Path(x) for x in sys.argv[1:]))
