"""After scoring, compare a known operator's sensitivity threshold with a traced transient."""
import csv
import hashlib
from pathlib import Path
import sys

from replay import ROOT, write
from mempred import ModelGraphSpec, extract_facts, prepare_candidate, prepare_prediction_context
from mempred.prediction import _execute
from mempred.snapshot_replay import SafeSnapshotUnpickler, _format_stack


def records(path):
    with path.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def diagnose(dest):
    inputs = ROOT / "outputs/pre-run-inputs-144"
    captures = {c["sha256"]: c for c in records(ROOT / "evidence/2026-12-16-sampling/captures.csv")}
    snapshots = {int(c["id"]): c for c in records(ROOT / "outputs/step3-qwen4-check/snapshot_step3_rank0_144.csv")}
    comparison = {int(c["id"]): c for c in records(dest / "comparison.csv")}
    rows = []
    for i in (34, 36):
        case, step = comparison[i], snapshots[i]
        work, = inputs.parent.glob(f"skill-eval-r8/g*/work/{i}")
        graph = ModelGraphSpec.from_json(work / "graph.json")
        facts = extract_facts(inputs, case_index="index/cases_144.json", case_id=i,
                              env_profiles="04_env_specs/env_profiles.json")
        ctx = prepare_prediction_context(graph, dict(rank=0, device_id=int(case["physical_device"]), num_steps=3),
                                         facts=facts, evidence_root=inputs)
        result = _execute(prepare_candidate(ctx, rank=0)._ranks[0])
        if result.steady_peak["peak_bytes"] != int(case["steady_B"]):
            raise ValueError("Replay changed")
        site, = [s for s in result.framework_profile["audit"]["peak_impact"]
                 if s["name"] == "lm_head.backward.op_workspace" and s["review"] == "unbounded"]
        hit = site["windows"]["steady"]
        capture = captures[step["source_sha256"]]
        if any(case[k] != capture[k] for k in ("rank", "physical_device")) or step["step"] != "3":
            raise ValueError("Mismatched snapshot")
        with (ROOT / "outputs/sampling" / capture["sampling_relative_path"]).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != capture["sha256"]:
                raise ValueError("Snapshot changed")
            stream.seek(0)
            trace = SafeSnapshotUnpickler(stream).load()["device_traces"][int(capture["trace_device"])]
        # Require the same address, size and operator on adjacent alloc/free events.
        size, index = max((a["size"], j) for j, (a, b) in enumerate(zip(trace, trace[1:]))
                          if a["action"] == "alloc" and b["action"] == "free_requested"
                          and (a["addr"], a["size"]) == (b["addr"], b["size"])
                          and all("matmul_backward" in _format_stack(e) for e in (a, b)))
        rows.append(dict(id=i, rank=case["rank"], physical_device=case["physical_device"], step=3,
                         predicted_headroom_B=hit["headroom_bytes"], transient_B=size, alloc_event=index,
                         free_event=index+1, snapshot_peak_event=step["peak_event"],
                         triggers_peak=index == int(step["peak_event"])))
    write(dest / "matmul.csv", rows)


if __name__ == "__main__":
    diagnose(Path(sys.argv[1]))
