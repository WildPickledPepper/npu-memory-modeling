"""Reproduce sealed rank zero, then simulate the other ranks without transferring approval."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys

LOCK = "602c5a330afd9f8ac3dd9be887657105746a886fd8a56ce77a3d912fefdb4af8"
DEVICES = (0, 1, 2, 3, 6, 7)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def replay(root, group, engine):
    from mempred import prepare_candidate, prepare_prediction_context, predict_rank
    from mempred.review_batch import _engine, _load, _validate_bundle
    from mempred.framework_spec import _digest
    from mempred.graph_review import review_graph, review_candidate
    from mempred.graph_patch import patch_graph

    manifest = read(root/f"{group}.json")
    work = root/group/"work"
    state = read(work/"session.json")
    require(state["binding"] == _digest([manifest, str(root/"input"), _engine()]), "Batch binding")
    require(set(state["sealed"]) == {j["id"] for j in manifest["cases"]}, "Incomplete batch")
    rows = []
    for job in manifest["cases"]:
        case = job["id"]
        folder = work/"cases"/case
        final = state["sealed"][case]
        kind = final["status"]
        require(kind in ("prediction", "diagnostic"), "Missing receipt")
        bundle = folder/kind
        _validate_bundle(bundle, final["bundle"])
        seal = read(bundle/"seal.json")
        require(read(bundle/"case.json") == final and final["binding"] == state["binding"]
                and final["case"] == case and seal["purpose"] == kind
                and seal["engine_source_sha256"] == engine, "Changed seal")
        draft, kw, plan, opts = _load(root/"input", job, {})
        require(_digest([draft.fingerprint(), opts]) == final["frozen"] == state["frozen"][case],
                "Changed input")
        edits = state["revisions"].get(case, {})
        plan.update(edits.get("plan", {}))
        graph = edits.get("graph", draft.graph)
        if "edits" in edits:
            graph = patch_graph(draft.graph, dict(graph_sha256=_digest(graph), edits=edits["edits"]))
        require(graph == read(folder/"graph.json") and graph["inputs"] == draft.graph["inputs"]
                and graph["dims"] == draft.graph["dims"], "Changed workload")
        ctx = prepare_prediction_context(graph, plan, **kw)
        bound = review_graph(graph, ctx.plan, ctx.facts, ctx.evidence_root, draft=draft.graph,
                             draft_plan=draft.plan, decisions=read(folder/"base.json"))
        point = prepare_candidate(prepare_prediction_context(bound, plan, **kw), opts, rank=0)
        if point._ranks[0].inputs[3]["audit"]["graph_review"]["status"] == "recheck_candidate":
            bound = review_candidate(point, decisions=read(folder/"candidate.json"))
            point = prepare_candidate(prepare_prediction_context(bound, plan, **kw), opts, rank=0)
        require(bound == read(folder/"reviewed.json") and sha(folder/"reviewed.json") == final["reviewed"],
                "Review mismatch")
        result = predict_rank(point, rank=0, quick=kind == "diagnostic", sensitivity=False)
        review = result.framework_profile["audit"]["graph_review"]
        require(bool(review["blockers"]) == (kind == "diagnostic"), "Wrong purpose")
        summary = read(bundle/"prediction_summary.json")
        for field in ("steady_peak", "cold_peak"):
            require(all(getattr(result, field)[k] == summary[field][k]
                        for k in ("step", "peak_bytes", "phase", "op")), "Replay mismatch")
        for rank, device in enumerate(DEVICES):
            if rank:
                local = prepare_prediction_context(graph, dict(plan, rank=rank, device_id=device), **kw)
                result = predict_rank(local, opts, rank=rank, quick=True, sensitivity=False)
            pk = result.steady_peak
            require((result.rank, result.device_id, result.metric_scope, pk["step"]) ==
                    (rank, device, "logical_device_allocated_bytes", 3), "Changed scope")
            rows.append(dict(case=case, rank=rank, device=device, step=3, purpose=kind if not rank else "simulation",
                             rank0_bundle=final["bundle"], base_B=result.static_ledger.resident_steady_bytes,
                             cold_B=result.cold_peak["peak_bytes"], predicted_B=pk["peak_bytes"],
                             trigger=pk["op"], phase=pk["phase"], parameters=result.model_summary["device_parameter_elements"],
                             config_hash=sha(root/"input"/job["source"]["model_config"]),
                             trainer_hash=sha(root/"input"/job["source"]["trainer"])))
        print(case, kind, "replayed", flush=True)
    return rows


def main(root, evidence, group, dest):
    require(sha(root/"lock.json") == LOCK, "Unexpected input lock")
    lock = read(root/"lock.json")
    for name, digest in lock.items():
        require(sha(root/name) == digest, f"Changed input {name}")
    sys.path.insert(0, str(root/"src"))
    engine = {k.removeprefix("src/mempred/"): v for k, v in lock.items()
              if k.startswith("src/mempred/") and k.endswith(".py")}
    rows = replay(root, group, engine)
    path = evidence if group == "A" else evidence/"extended"
    with (path/"steps.csv").open(encoding="utf-8") as f:
        measured = [r for r in csv.DictReader(f) if r["step"] == "3" and r["case"].startswith(group)]
    ref = {(r["case"], int(r["rank"])): r for r in measured}
    require(len(ref) == len(measured) == len(rows), "Wrong reference count")
    for row in rows:
        m = ref[row["case"], row["rank"]]
        require(m["config_sha256"] == row["config_hash"] and m["source_sha256"] == row["trainer_hash"]
                and row["device"] == int(m["physical_device"]), "Training metadata mismatch")
        row["measured_parameters"] = int(m["parameters"])
        row["measured_phase"] = m["peak_phase"]
        for key, column in (("snapshot", "replay_B"), ("counter", "peak_B")):
            value = row[key+"_B"] = int(m[column])
            row[key+"_error_pct"] = round(100*(row["predicted_B"]-value)/value, 6)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    valid = [r for r in rows if r["purpose"] == "prediction"]
    if valid:
        print("rank 0 MAPE", mean(abs(r["snapshot_error_pct"]) for r in valid))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("group", choices="ABC")
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    main(args.root.resolve(), args.evidence, args.group, args.dest)
