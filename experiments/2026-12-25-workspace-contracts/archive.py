"""Preserve historical execution plans while migrating duplicated source graphs."""
import csv
from pathlib import Path
import sys
from collections import Counter

from lineage import read, identity

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"experiments/2026-12-24-offline-operators"))
from inventory import plan_for, ModelGraphSpec
from mempred.engine import _simulate_events


def main(root, out):
    backend = read(out/"profile.json")
    folders = sorted((root/"r15").glob("g*/work/cases/*/graph.json"))
    with (out/"graphs.csv").open(encoding="utf8") as f:
        peaks = [row for row in csv.DictReader(f) if row["series"] == "r15"]
    assert len(peaks) == len(folders) == 144
    current = {path.parent.name: (path.parent, int(row["estimated_B"]))
               for path, row in zip(folders, peaks, strict=True)}
    result, cache = [], {}
    with (out/"lineage.csv").open(encoding="utf8") as f:
        jobs = list(csv.DictReader(f))
    for job in jobs:
        case = job["case"]
        folder, baseline = current[case]
        path, = (root/job["series"]).glob(f"**/{case}/revised.json")
        summary = read(path.parent/job["original_purpose"]/"prediction_summary.json")
        plan = plan_for(summary["plan_summary"])
        graph = read(folder/"graph.json")
        assert identity(read(path)) == identity(graph)
        current_plan = read(folder/"plan.json")
        if (folder/"effective.json").exists():
            effective = read(folder/"effective.json")
            graph, current_plan = effective["graph"], effective["plan"]
        inputs = plan_for(current_plan)
        changes = sorted(k for k in plan.__dataclass_fields__ if getattr(plan, k) != getattr(inputs, k))
        if not changes:
            method, peak = "same_effective_plan", baseline
        else:
            key = case, repr(plan)
            if key not in cache:
                g, _, sweep = _simulate_events(ModelGraphSpec.from_dict(graph), plan, None, backend)
                missing = [op for (op, phase, status) in g.backend.workspace_audit.counts
                           if "unknown" in status]
                if missing:
                    raise ValueError(f"Unsupported archived paths {missing}")
                cache[key] = sweep.steady_peak["peak_bytes"]
            method, peak = "replay_archived_plan", cache[key]
        result.append(dict(series=job["series"], case=case, method=method, rank=plan.rank,
                           changed_fields="|".join(changes), steady_B=peak))
    with (out/"archive.csv").open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)
    print(Counter(row["method"] for row in result), len(cache))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
