"""R12. Verify and replay completed groups without loading references. Score only the full set."""
import argparse
import csv
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2026-12-22-review-blind"))
from verify import check_bundle, load, require, sha


LOCK = "7447decc9c3a2b0af32c248e071f77b16c913f97ef456a1277ddebe17c8bae55"
CONTROLS = "4ff06901af75b6a471c672ac121b0656ee188afeb7d16a3523e7cbd6c38fb3f2"


def check_inputs(root):
    require(sha((root / "lock.json").read_bytes()) == LOCK, "Unexpected R12 snapshot")
    require(sha((root / "control/seal.json").read_bytes()) == CONTROLS, "Unexpected control snapshot")
    frozen = load(root / "lock.json")
    for name, digest in frozen.items():
        path = (root / name).resolve()
        require(path.is_relative_to(root) and sha(path.read_bytes()) == digest, f"Changed input {name}")
    engine = {k.removeprefix("src/mempred/"): v for k, v in frozen.items()
              if k.startswith("src/mempred/") and k.endswith(".py")}
    require(engine and set(engine) == {p.relative_to(root / "src/mempred").as_posix()
                                       for p in (root / "src/mempred").rglob("*.py")}, "Engine changed")
    groups = load(root / "groups.json")
    require(sorted(i for ids in groups.values() for i in ids) == list(range(1, 145)), "Invalid assignment")
    sys.path.insert(0, str(root / "src"))
    return engine, groups


def verify_prediction(root, group, i, engine, controls, receipts):
    from mempred import prepare_candidate, prepare_prediction_context, predict_rank
    from mempred.graph_review import review_graph
    from mempred.framework_spec import _digest

    directory = root / group / str(i)

    def get(name):
        return load(directory / (name + ".json"))

    control = root / "control" / f"{i}.json"
    require(sha(control.read_bytes()) == controls[str(i)], f"Control changed for {i}")
    base = load(control)
    bundle, seal = check_bundle(directory / "prediction", engine)
    timing = get("timing")
    require(timing["bundle"] == bundle and seal["purpose"] == "prediction", "Unsealed or diagnostic output")
    case, facts, graph, options = get("case"), get("facts"), get("reviewed"), get("used_options")
    require(case["id"] == base["id"] == i and base["group"] == group, "Wrong case")
    for field, key in (("draft", "graph"), ("facts", "facts"), ("plan", "plan"), ("options", "options")):
        require(_digest(get(field)) == base[key], f"Control {field} differs")
    evidence = root / "input"
    ctx = prepare_prediction_context(graph, get("revised_plan"), facts=facts, evidence_root=evidence)
    original = prepare_prediction_context(get("draft"), get("plan"), facts=facts, evidence_root=evidence)
    sheet = get("final-checks")
    require(review_graph(get("revised"), ctx.plan, ctx.facts, evidence, draft=get("draft"),
                         draft_plan=original.plan, decisions=sheet) == graph, "Review mismatch")
    for key, decision in sheet["decisions"].items():
        if not decision.get("reused_from"):
            continue
        prior = receipts.get(decision["reused_from"])
        require(prior is not None and prior["finished"] < timing["finished"], "Missing earlier group review")
        previous = load(root / group / str(prior["id"]) / "reviewed.json")
        eligible = review_graph(get("revised"), ctx.plan, ctx.facts, evidence, draft=get("draft"),
                                draft_plan=original.plan, previous=previous)
        require(eligible["decisions"][key] == decision, "Unsupported review reuse")
    point = prepare_candidate(ctx, options, rank=0)
    plan = point.plan
    cfg = load(evidence / case["resolved_config_path"])
    for field in ("world_size", "tp_size", "cp_size", "ep_size", "pp_size", "activation_offload",
                  "cpu_offload_params", "cpu_offload_optimizer", "weight_dtype", "compute_dtype"):
        if field in cfg:
            require(getattr(plan, field) == cfg[field], f"Different {field}")
    require(point.graph.dims["S"] == case["seq_len"] and point.graph.dims["B"] == case["micro_batch_size"],
            "Input shape differs")
    require(plan.grad_accum_steps == original.plan.grad_accum_steps, "Accumulation differs from resolved workload")
    replay = predict_rank(point, rank=0, quick=True)
    summary = get("prediction/prediction_summary")
    peak = replay.steady_peak
    require(_digest(summary["plan_summary"]) == _digest(replay.plan_summary), "Effective plan changed")
    require(summary["metric_scope"] == replay.metric_scope and summary["steady_peak"]["step"] == 3
            and summary["steady_peak"]["peak_bytes"] == peak["peak_bytes"], "Summary mismatch")
    audit = replay.framework_profile["audit"]
    review = audit["graph_review"]
    require(summary["framework_profile"]["audit"]["graph_review"] == review, "Review status changed")
    require(seal["model_graph_sha256"] == audit["graph"]["graph_sha256"], "Graph changed")
    require(seal["rank"] == replay.rank == 0 and
            seal["device_id"] == replay.device_id == case["physical_device_ids"][0] and
            peak["step"] == 3 and plan.num_steps == 3 and
            replay.metric_scope == "logical_device_allocated_bytes", "Window mismatch")
    if "error" not in base:
        require((base["rank"], base["device"], base["step"], base["scope"], base["world"]) ==
                (replay.rank, replay.device_id, 3, replay.metric_scope, plan.world_size), "Control mismatch")
    require((peak["peak_bytes"], peak["op"], peak["phase"], replay.cold_peak["peak_bytes"]) ==
            (seal["steady_peak_bytes"], seal["steady_peak_op"], seal["steady_peak_phase"],
             summary["cold_peak"]["peak_bytes"]), "Peak replay differs")
    durations = {k: timing[k] for k in ("prepare_s", "predict_s", "export_s")}
    program = sum(durations.values())
    require(min(durations.values()) >= 0 and program > 0, "Missing timing")
    changes = sheet.get("changes", {})
    structural = changes.get("order_changed", False) or any(
        any(changes.get(category, {}).values()) for category in ("nodes", "parameters", "buffers", "blocks"))
    return dict(id=i, group=group, model=case["model_name"], family=case["model_family"],
                framework=case["framework_entry"], mode=case["mode"], rank=0,
                physical_device=plan.device_id, cards=plan.world_size, step=3,
                baseline_status="blocked" if "error" in base else "ok", baseline_B=base.get("peak_B"),
                reviewed_B=peak["peak_bytes"], trigger=peak["op"], phase=peak["phase"],
                graph_changed=_digest(get("draft")) != _digest(get("revised")),
                structure_changed=structural, decisions=len(sheet["decisions"]),
                plan_changed=original.plan.to_dict() != ctx.plan.to_dict(),
                options_changed=get("options") != options, status=review["status"],
                reused=len(review["reused"]), unresolved=len(review["unresolved"]),
                unknown=review["unknown_count"], seconds=round(program, 4),
                **{k: round(v, 4) for k, v in durations.items()}, bundle_sha256=bundle)


def save(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def score(rows, reference):
    require(sorted(row["id"] for row in rows) == list(range(1, 145)), "Incomplete predictions")
    with reference.open(encoding="utf-8-sig") as f:
        source = list(csv.DictReader(f))
    refs = {int(row["id"]): row for row in source}
    require(len(source) == len(refs) == 144 and set(refs) == set(range(1, 145)), "Invalid reference IDs")
    for row in rows:
        ref = refs[row["id"]]
        require(all(row[k] == int(ref[k]) for k in ("rank", "physical_device", "cards")), "Reference mismatch")
        actual = row["snapshot_step3_B"] = int(ref["snapshot_step3_B"])
        require(actual > 0, "Invalid measured peak")
        for name in ("baseline", "reviewed"):
            value = row[name + "_B"]
            delta = None if value is None else value - actual
            row[name + "_error_pct"] = None if delta is None else round(100 * delta / actual, 6)
            row[name + "_abs_error_GiB"] = None if delta is None else round(abs(delta) / 2**30, 6)
    pairs = [row for row in rows if row["baseline_B"] is not None]
    for name, group in (("baseline", pairs), ("reviewed", pairs), ("reviewed", rows)):
        if not group:
            continue
        errors = [abs(r[name + "_error_pct"]) for r in group]
        mae = statistics.mean(abs(r[name + "_B"] - r["snapshot_step3_B"]) for r in group) / 2**30
        print(name, len(group), "MAE (GiB)", mae, "MAPE", statistics.mean(errors),
              "within5", sum(e <= 5 for e in errors))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--group")
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    require(not args.out.exists(), "Choose a new output path")
    require(not (args.reference and args.group), "Never score a partial group")
    engine, groups = check_inputs(root)
    controls = load(root / "control/seal.json")
    rows = []
    for group in ([args.group] if args.group else groups):
        receipts = {}
        for i in groups[group]:
            folder = root / group / str(i)
            receipt = load(folder / "reviewed.json")["agent_review"]["sha256"]
            receipts[receipt] = dict(id=i, finished=load(folder / "timing.json")["finished"])
        for i in groups[group]:
            rows.append(verify_prediction(root, group, i, engine, controls, receipts))
            print("Replay verified", i, flush=True)
    if args.reference:
        score(rows, args.reference)
    save(sorted(rows, key=lambda r: r["id"]), args.out)


if __name__ == "__main__":
    main()
