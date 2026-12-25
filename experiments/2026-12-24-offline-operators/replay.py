"""Offline graph audit and six-card retrospective. No target model or device imports."""
from collections import Counter
import csv
from dataclasses import replace
import json
from pathlib import Path
import sys

from inventory import ROOT, sources, plan_for, read
from mempred import ModelGraphSpec
from mempred.engine import _simulate_events


def write(path, rows):
    with path.open("x", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(root, out):
    config = read(out/"profile.json")
    rows, coverage = [], Counter()
    for series, raw, fields in sources(root):
        if series not in ("r15", "search", "six-skill-r1"):
            continue
        if series == "search":
            for block in raw["blocks"]:
                for op in block["ops"]:
                    if op["op"] == "view" and op["id"].endswith(".ctx_v"):
                        op["op"] = "reshape"
        graph = ModelGraphSpec.from_dict(raw)
        plan = plan_for(fields)
        memory, _, sweep = _simulate_events(graph, plan, None, config)
        for (op, phase, status), count in memory.backend.workspace_audit.counts.items():
            coverage[series, op, phase, status] += count
        rows.append(dict(series=series, index=len(rows)+1, framework=plan.framework_profile,
                         rank=plan.rank, step=sweep.steady_peak["step"],
                         estimated_B=sweep.steady_peak["peak_bytes"], trigger=sweep.steady_peak["op"]))
        del memory, sweep
    write(out/"graphs.csv", rows)
    write(out/"coverage.csv", [dict(series=s, op=o, phase=p, status=k, calls=v)
                               for (s, o, p, k), v in sorted(coverage.items())])


def historical(root, out):
    config = read(out/"profile.json")
    rows = []
    with (ROOT/"evidence/2026-12-24-a2-operators/replay.csv").open(encoding="utf8") as f:
        for item in csv.DictReader(f):
            case = item["case"]
            folder = root/case[0]/"work/cases"/case
            plan = replace(plan_for(read(folder/"plan.json")), rank=int(item["rank"]),
                           device_id=int(item["device"]))
            graph = ModelGraphSpec.from_json(folder/"graph.json")
            memory, _, sweep = _simulate_events(graph, plan, None, config)
            peak = sweep.steady_peak
            measured = int(item["counter_B"])
            assert peak["step"] == int(item["step"]) == 3
            rows.append(dict(case=case, rank=plan.rank, device=plan.device_id, step=3,
                             counter_B=measured, prior_B=item["after_B"], estimated_B=peak["peak_bytes"],
                             trigger=peak["op"], error_pct=round(100*(peak["peak_bytes"]/measured-1), 5)))
            del memory, sweep
    write(out/"six.csv", rows)


if __name__ == "__main__":
    root, out = map(Path, sys.argv[1:3])
    historical(root/"six-skill-r1", out)
    run(root, out)
