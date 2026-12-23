"""Verify R13 before joining measurements. A diagnostic never counts as a formal prediction."""
import argparse
import csv
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2026-12-22-full-review"))
from score import check_bundle, load, require, sha


LOCK = "4f4832f8c5a8360b9b6a757076d81e1f64d9e3d51c87ab24a697dc90a2c3fd0e"
CONTROL = "b3d102f941c0add2514b5d1f6fc499daad23f1007bd15d46a14082c0b9e9990a"


def snapshot(root):
    require(sha((root / "lock.json").read_bytes()) == LOCK, "Changed R13 snapshot")
    frozen = load(root / "lock.json")
    for name, digest in frozen.items():
        path = (root / name).resolve()
        require(path.is_relative_to(root) and sha(path.read_bytes()) == digest, f"Changed {name}")
    engine = {k.removeprefix("src/mempred/"): v for k, v in frozen.items()
              if k.startswith("src/mempred/") and k.endswith(".py")}
    pkg = root / "src/mempred"
    require(set(engine) == {p.relative_to(pkg).as_posix() for p in pkg.rglob("*.py")}, "Unexpected code")
    groups = load(root / "groups.json")
    require(sorted(i for ids in groups.values() for i in ids) == list(range(1, 145)), "Invalid assignment")
    control = root / "control/seal.json"
    require(sha(control.read_bytes()) == CONTROL, "Changed control seal")
    sys.path.insert(0, str(root / "src"))
    return groups, engine, load(control)


def verify(root, group, i, engine, controls, receipts):
    from mempred import prepare_candidate, prepare_prediction_context, predict_rank, review_candidate
    from mempred.graph_review import review_graph
    from mempred.framework_spec import _digest

    d = root / group / str(i)

    def get(key):
        return load(d / (key + ".json"))

    c = get("case")
    path = root / "control" / f"{i}.json"
    require(sha(path.read_bytes()) == controls[str(i)], "Control changed")
    control = load(path)
    require(c["id"] == control["id"] == i and control["group"] == group, "Wrong case")
    for field, key in (("draft", "graph"), ("facts", "facts"), ("plan", "plan"), ("options", "options")):
        require(_digest(get(field)) == control[key], f"Different control {field}")
    row = dict(id=i, group=group, family=c["model_family"], model=c["model_name"], framework=c["framework_entry"],
               mode=c["mode"], cards=c["world_size"], rank=0, physical_device=c["physical_device_ids"][0],
               step=3, baseline_B=control.get("peak_B"), reviewed_B=None, diagnostic_B=None)
    if (d / "failure.json").exists():
        failure = get("failure")
        require(failure.get("reason") and not any((d / k).exists() for k in ("prediction", "diagnostic", "timing.json")),
                "Missing reason or ambiguous failure")
        return dict(row, purpose="failure", failure_sha256=sha((d / "failure.json").read_bytes()))
    timing = get("timing")
    purpose = timing["purpose"]
    require(purpose in ("prediction", "diagnostic"), "Unknown purpose")
    diagnostic = purpose == "diagnostic"
    require((d / "blocked.json").exists() == diagnostic and not
            (d / ("prediction" if diagnostic else "diagnostic")).exists(), "Ambiguous bundle")
    digest, seal = check_bundle(d / purpose, engine)
    require(digest == timing["bundle"] and seal["purpose"] == purpose, "Wrong seal")
    evidence = root / "input"
    kw = dict(facts=get("facts"), evidence_root=evidence)
    draft, graph, plan, options = get("draft"), get("revised"), get("revised_plan"), get("used_options")
    original = prepare_prediction_context(draft, get("plan"), **kw)
    context = prepare_prediction_context(graph, plan, **kw)
    args = dict(draft=draft, draft_plan=original.plan)
    sheet = get("final-checks")
    bound = review_graph(graph, context.plan, context.facts, evidence, **args, decisions=sheet)
    reused = {}
    for key, decision in sheet["decisions"].items():
        prior = decision.get("reused_from")
        if prior:
            require(prior in receipts and receipts[prior][0] < timing["finished"], "Invalid reuse provenance")
            if prior not in reused:
                previous = load(receipts[prior][1] / "reviewed.json")
                reused[prior] = review_graph(graph, context.plan, context.facts, evidence, **args, previous=previous)
            require(reused[prior]["decisions"][key] == decision, "Ineligible reused check")
    receipts[bound["agent_review"]["sha256"]] = (timing["finished"], d)
    point = prepare_candidate(prepare_prediction_context(bound, plan, **kw), options, rank=0)
    candidate = (d / "candidate-checks.json").exists()
    if candidate:
        answers = get("candidate-checks")
        proposed = review_candidate(point)
        for k, answer in answers["worksheet"]["decisions"].items():
            if answer.get("reused_from"):
                require(proposed["worksheet"]["decisions"][k] == answer, "Invalid candidate reuse")
        bound = review_candidate(point, decisions=answers)
        point = prepare_candidate(prepare_prediction_context(bound, plan, **kw), options, rank=0)
    require(bound == get("reviewed"), "Review binding mismatch")
    effective = point.plan
    cfg = load(evidence / c["resolved_config_path"])
    for k in ("tp_size", "cp_size", "ep_size", "pp_size", "activation_offload", "cpu_offload_params",
              "cpu_offload_optimizer", "weight_dtype", "compute_dtype"):
        if k in cfg:
            require(getattr(effective, k) == cfg[k], f"Different {k}")
    require(point.graph.dims["B"] == c["micro_batch_size"] and point.graph.dims["S"] == c["seq_len"]
            and effective.world_size == c["world_size"] and effective.num_steps == 3
            and effective.grad_accum_steps == original.plan.grad_accum_steps, "Changed workload")
    replay = predict_rank(point, rank=0, quick=diagnostic, sensitivity=False)
    audit = replay.framework_profile["audit"]
    review = audit["graph_review"]
    require(bool(review["blockers"]) == diagnostic, "Incorrect classification")
    if diagnostic:
        require(get("blocked")["blockers"] == review["blockers"] and get("blocked")["reason"], "Bad blockers")
    summary = get(purpose + "/prediction_summary")
    require(summary["framework_profile"]["audit"]["graph_review"] == review
            and summary["framework_profile"]["audit"]["purpose"] == purpose
            and _digest(summary["plan_summary"]) == _digest(replay.plan_summary)
            and seal["model_graph_sha256"] == audit["graph"]["graph_sha256"], "Review or plan changed")
    peak = replay.steady_peak
    require(replay.rank == seal["rank"] == 0 and replay.device_id == seal["device_id"] == row["physical_device"]
            and peak["step"] == 3 and replay.metric_scope == "logical_device_allocated_bytes", "Scope mismatch")
    require((peak["peak_bytes"], peak["op"], peak["phase"]) ==
            (seal["steady_peak_bytes"], seal["steady_peak_op"], seal["steady_peak_phase"])
            and all(summary[p][k] == getattr(replay, p)[k] for p in ("cold_peak", "steady_peak")
                    for k in ("step", "peak_bytes", "op", "phase")), "Peak mismatch")
    times = {k: timing[k] for k in ("prepare_s", "predict_s", "export_s")}
    require(min(times.values()) >= 0 and sum(times.values()) > 0, "Missing duration")
    row["diagnostic_B" if diagnostic else "reviewed_B"] = peak["peak_bytes"]
    changes = sheet.get("changes", {})
    return dict(row, purpose=purpose, status=review["status"], blockers="|".join(review["blockers"]),
                candidate=candidate, trigger=peak["op"], phase=peak["phase"], bundle_sha256=digest,
                structure_changed=changes.get("order_changed", False) or any(
                    any(changes.get(k, {}).values()) for k in ("nodes", "parameters", "buffers", "blocks")),
                plan_changed=context.plan.to_dict() != original.plan.to_dict(), options_changed=options != get("options"),
                base_checks=len(sheet["decisions"]), base_reused=sum(bool(v.get("reused_from"))
                for v in sheet["decisions"].values()), unresolved=len(review["unresolved"]),
                seconds=round(sum(times.values()), 5), **{k: round(v, 5) for k, v in times.items()})


def compare(rows, reference):
    require(sorted(r["id"] for r in rows) == list(range(1, 145)), "Not all cases finalized")
    with reference.open(encoding="utf-8-sig") as f:
        source = list(csv.DictReader(f))
    refs = {int(r["id"]): r for r in source}
    require(len(source) == len(refs) == 144, "Reference count mismatch")
    for row in rows:
        ref = refs[row["id"]]
        require(all(row[k] == int(ref[k]) for k in ("rank", "physical_device", "cards")), "Device mismatch")
        actual = row["snapshot_step3_B"] = int(ref["snapshot_step3_B"])
        require(actual > 0, "Invalid reference")
        for name in ("reviewed", "baseline", "diagnostic"):
            peak = row[name + "_B"]
            if peak is not None:
                row[name + "_error_pct"] = round(100 * (peak - actual) / actual, 6)
                row[name + "_abs_error_GiB"] = round(abs(peak - actual) / 2**30, 6)
    approved = [r for r in rows if r["purpose"] == "prediction"]
    paired = [r for r in approved if r["baseline_B"] is not None]
    for name, data in (("reviewed", approved), ("baseline", paired), ("reviewed", paired)):
        if data:
            print(name, len(data), "MAPE", mean(abs(r[name + "_error_pct"]) for r in data),
                  "MAE (GiB)", mean(r[name + "_abs_error_GiB"] for r in data))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--group")
    mode.add_argument("--reference", type=Path)
    args = parser.parse_args()
    require(not args.output.exists(), "Choose a fresh path")
    root = args.root.resolve()
    groups, engine, controls = snapshot(root)
    rows = []
    for group in ([args.group] if args.group else groups):
        def finished(i):
            d = root / group / str(i)
            return float("inf") if (d / "failure.json").exists() else load(d / "timing.json")["finished"]
        receipts = {}
        for i in sorted(groups[group], key=finished):
            rows.append(verify(root, group, i, engine, controls, receipts))
            print("Verified", i, rows[-1]["purpose"], flush=True)
    if args.reference:
        compare(rows, args.reference)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: r["id"]))


if __name__ == "__main__":
    main()
