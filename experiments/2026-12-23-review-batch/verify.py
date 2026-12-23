"""Verify completed R15 groups and replay the bound graph before any reference join."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from statistics import mean, median

from control import load, require, sha, snapshot


CONTROL = "4a46d5026d91ff0c7fc3e97630b65b8763319f97cf1309e1cb0b3ca5a17a5e4a"


def verify_case(root, group, job, session, control, failures, engine):
    from mempred import prepare_candidate, prepare_prediction_context, predict_rank, review_candidate
    from mempred.framework_spec import _digest
    from mempred.graph_patch import patch_graph
    from mempred.graph_review import review_graph
    from mempred.review_batch import _load, _validate_bundle

    key = str(job["id"])
    folder = root/group/"work/cases"/key
    row = dict(id=int(key), group=group, rank=control["rank"], physical_device=control["device"],
               cards=control["cards"], step=control["step"], automatic_B=control["peak_B"])
    if key in failures:
        require(failures[key] and key not in session["sealed"] and
                not any((folder/name).exists() for name in ("diagnostic", "prediction")), "Ambiguous failure")
        return dict(row, purpose="failure")
    final = session["sealed"][key]
    purpose = final["status"]
    require(purpose in ("prediction", "diagnostic"), "Missing sealed result")
    require(sum((folder/name).exists() for name in ("prediction", "diagnostic")) == 1, "Duplicate exports")
    bundle = folder / purpose
    require(load(bundle/"case.json") == final and final["batch"] == session["batch"] and
            final["case"] == key and final["binding"] == session["binding"], "Case binding mismatch")
    _validate_bundle(bundle, final["bundle"])
    seal = load(bundle/"seal.json")
    require(seal["engine_source_sha256"] == engine and seal["purpose"] == purpose and
            set(seal["artifacts_sha256"]) == {"prediction_summary.json", "event_table.csv",
                                            "event_table.md", "curve_report.html"}, "Wrong engine or outputs")
    require(sha(folder/"reviewed.json") == final["reviewed"], "Review was modified")
    draft, kw, plan, options = _load(root/"input", job, {})
    require(_digest([draft.fingerprint(), options]) == control["inputs"] == final["frozen"] ==
            session["frozen"][key], "Different inputs")
    require(_digest(load(folder/"draft.json")) == control["graph"] == _digest(draft.graph)
            and load(folder/"facts.json") == draft.facts, "Draft or facts changed")
    edits = session["revisions"].get(key, {})
    graph = edits.get("graph", draft.graph)
    if "edits" in edits:
        graph = patch_graph(draft.graph, dict(graph_sha256=control["graph"], edits=edits["edits"]))
    require(graph == load(folder/"graph.json") and graph["inputs"] == draft.graph["inputs"]
            and graph["dims"] == draft.graph["dims"], "Graph revision mismatch")
    plan = {**plan, **edits.get("plan", {})}
    ctx = prepare_prediction_context(graph, plan, **kw)
    require(_digest(ctx.plan.to_dict()) == _digest(load(folder/"plan.json")), "Plan changed")
    base = load(folder/"base.json")
    bound = review_graph(graph, ctx.plan, ctx.facts, ctx.evidence_root, draft=draft.graph,
                         draft_plan=draft.plan, decisions=base)
    sheets = [base]

    def build():
        return prepare_candidate(prepare_prediction_context(bound, plan, **kw), options, rank=0)

    point = build()
    if point._ranks[0].inputs[3]["audit"]["graph_review"]["status"] == "recheck_candidate":
        candidate = load(folder/"candidate.json")
        auto = review_candidate(point)
        for k, v in candidate["worksheet"]["decisions"].items():
            if v.get("reused_from"):
                require(v == auto["worksheet"]["decisions"][k], "Invalid reuse")
        sheets.append(candidate["worksheet"])
        bound = review_candidate(point, decisions=candidate)
        point = build()
    require(bound == load(folder/"reviewed.json"), "Cannot reproduce review")
    original = prepare_candidate(draft, options, rank=0)
    for field in ("rank", "device_id", "world_size", "num_steps", "tp_size", "cp_size", "ep_size",
                  "pp_size", "grad_accum_steps", "weight_dtype", "compute_dtype", "activation_offload",
                  "cpu_offload_params", "cpu_offload_optimizer", "sharding_strategy"):
        require(getattr(original.plan, field) == getattr(point.plan, field), f"Workload changed: {field}")
    require(point.graph.dims == original.graph.dims, "Effective dimensions changed")
    diagnostic = purpose == "diagnostic"
    result = predict_rank(point, rank=0, quick=diagnostic, sensitivity=False)
    summary = load(bundle/"prediction_summary.json")
    audit = result.framework_profile["audit"]
    review = audit["graph_review"]
    require(bool(review["blockers"]) == diagnostic and audit["purpose"] == purpose and
            summary["framework_profile"]["audit"]["graph_review"] == review and
            _digest(summary["plan_summary"]) == _digest(result.plan_summary) and
            seal["model_graph_sha256"] == audit["graph"]["graph_sha256"], "Audit mismatch")
    peak = result.steady_peak
    require((result.rank, result.device_id, result.metric_scope, peak["step"]) ==
            (0, row["physical_device"], "logical_device_allocated_bytes", 3), "Scope mismatch")
    # The v3 seal pins the cold peak through the summary artifact hash.
    require((seal["rank"], seal["device_id"], seal["steady_peak_bytes"], seal["steady_peak_op"],
             seal["steady_peak_phase"]) ==
            (result.rank, result.device_id, peak["peak_bytes"], peak["op"], peak["phase"]), "Replay mismatch")
    require(all(summary[name][k] == getattr(result, name)[k] for name in ("cold_peak", "steady_peak")
                for k in ("step", "peak_bytes", "op", "phase")), "Summary mismatch")
    answers = [a for sheet in sheets for a in sheet["decisions"].values()]
    require(all("basis" in a and "impact" in a for a in answers), "Incomplete structured answers")
    require(all(not a.get("reused_from") for a in base["decisions"].values()), "Unexpected external reuse")
    tool_s = [a["cases"][key] for a in session["attempts"] if key in a["cases"]]
    return dict(row, purpose=purpose, status=review["status"], blockers="|".join(review["blockers"]),
                reviewed_B=None if diagnostic else peak["peak_bytes"],
                diagnostic_B=peak["peak_bytes"] if diagnostic else None,
                trigger=peak["op"], phase=peak["phase"], bundle_sha256=final["bundle"],
                graph_revised=graph != draft.graph, plan_revised=ctx.plan != draft.plan, candidate=len(sheets)>1,
                base_checks=len(base["decisions"]), checks=len(answers),
                unresolved=sum(a["status"] == "unresolved" for a in answers),
                material=sum(a["impact"] == "material" for a in answers),
                predict_s=round(sum(a.get("predict_s", 0) for a in tool_s), 6),
                sealed_at=datetime.fromisoformat(seal["created_utc"]).timestamp())


def score(rows, path):
    require(sorted(r["id"] for r in rows) == list(range(1, 145)), "Not all cases verified")
    with path.open(encoding="utf-8-sig") as f:
        records = list(csv.DictReader(f))
    refs = {int(r["id"]): r for r in records}
    require(len(refs) == len(records) == 144, "Reference count mismatch")
    for row in rows:
        ref = refs[row["id"]]
        require(all(row[k] == int(ref[k]) for k in ("rank", "physical_device", "cards")), "Wrong reference")
        actual = row["snapshot_step3_B"] = int(ref["snapshot_step3_B"])
        require(actual > 0, "Invalid reference")
        for name in ("automatic", "reviewed", "diagnostic"):
            peak = row.get(name + "_B")
            if peak is not None:
                row[name + "_error_pct"] = round((peak-actual)*100/actual, 6)
                row[name + "_abs_error_GiB"] = round(abs(peak-actual)/2**30, 6)
    paired = [r for r in rows if r["purpose"] == "prediction"]
    for name in ("automatic", "reviewed"):
        if paired:
            print(name, len(paired), mean(abs(r[name+"_error_pct"]) for r in paired),
                  mean(r[name+"_abs_error_GiB"] for r in paired))
    if paired:
        print("Median prediction seconds", median(r["predict_s"] for r in paired))


def replay(args):
    row = verify_case(*args)
    print("Verified", row["id"], row["purpose"], flush=True)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--group")
    mode.add_argument("--reference", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    require(not args.output.exists(), "Choose a fresh output")
    batches = snapshot(root)
    from mempred.framework_spec import _digest
    from mempred.review_batch import _engine
    engine = {k.removeprefix("src/mempred/"): v for k, v in load(root/"lock.json").items()
              if k.startswith("src/mempred/") and k.endswith(".py")}
    require(sha(root/"control.json") == CONTROL, "Control changed")
    control = {r["id"]: r for r in load(root/"control.json")}
    tasks = []
    for group in ([args.group] if args.group else batches):
        work = root / group / "work"
        session = load(work/"session.json")
        require(session["binding"] == _digest([dict(cases=batches[group]), str(root/"input"), _engine()]),
                "Wrong session")
        require(session["attempts"] == load(work/"timing.json"), "Timing mismatch")
        failure = root/group/"failures.json"
        failures = load(failure) if failure.exists() else {}
        require(set(failures) | set(session["sealed"]) == {str(j["id"]) for j in batches[group]},
                "Incomplete batch")
        for job in batches[group]:
            tasks.append((root, group, job, session, control[job["id"]], failures, engine))
    if args.jobs == 1:
        rows = list(map(replay, tasks))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as workers:
            rows = list(workers.map(replay, tasks))
    if args.reference:
        score(rows, args.reference)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: r["id"]))


if __name__ == "__main__":
    main()
