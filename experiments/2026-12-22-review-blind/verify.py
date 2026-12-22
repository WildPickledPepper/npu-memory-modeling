"""Verify frozen inputs, graph reviews and replayed peaks before reading the comparison table."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(path.read_bytes().decode("utf-8-sig"))


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def check_bundle(folder, engine):
    seal = load(folder / "seal.json")
    expected = seal.pop("bundle_sha256")
    payload = json.dumps(seal, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    require(sha(payload) == expected, "Changed seal")
    require(seal["engine_source_sha256"] == engine, "Different engine")
    require(set(seal["artifacts_sha256"]) == {
        "prediction_summary.json", "event_table.csv", "event_table.md", "curve_report.html"},
        "Incomplete prediction bundle")
    for name, digest in seal["artifacts_sha256"].items():
        require(sha((folder / name).read_bytes()) == digest, f"Changed artifact {name}")
    return expected, seal


def verify_one(folder, root, engine, baseline):
    from mempred import prepare_candidate, prepare_prediction_context, predict_rank
    from mempred.framework_spec import _digest
    from mempred.graph_review import review_graph

    def get(name):
        return load(folder / (name + ".json"))

    bundle, seal = check_bundle(folder / "prediction", engine)
    case, facts = get("case"), get("facts")
    cfg = load(root / case["resolved_config_path"])
    graph, plan, options = get("reviewed"), get("revised_plan"), get("used_options")
    ctx = prepare_prediction_context(graph, plan, facts=facts, evidence_root=root)
    bound = review_graph(get("revised"), ctx.plan, ctx.facts, root,
                         draft=get("draft"), decisions=get("final-checks"))
    require(bound == graph, "Wrong graph or review worksheet")
    point = prepare_candidate(ctx, options, rank=0)
    replay = predict_rank(point)
    profile = replay.framework_profile
    audit = profile["audit"]
    review = audit["graph_review"]
    summary = load(folder / "prediction/prediction_summary.json")
    peak = replay.steady_peak
    require(review["sha256"] == summary["framework_profile"]["audit"]["graph_review"]["sha256"],
            "Review receipt mismatch")
    require(audit["graph"]["graph_sha256"] == seal["model_graph_sha256"], "Replayed graph differs")
    require((peak["peak_bytes"], peak["op"], peak["phase"], replay.cold_peak["peak_bytes"]) ==
            (seal["steady_peak_bytes"], seal["steady_peak_op"], seal["steady_peak_phase"],
             summary["cold_peak"]["peak_bytes"]), "Replayed peaks differ")
    require(peak["step"] == baseline["step"] == 3 and replay.rank == baseline["rank"] == seal["rank"] == 0
            and replay.device_id == baseline["device"] == seal["device_id"] == case["physical_device_ids"][0]
            and replay.metric_scope == baseline["scope"] == "logical_device_allocated_bytes", "Metric mismatch")
    for key in ("world_size", "fsdp_size", "ep_size", "tp_size", "cp_size", "pp_size", "grad_accum_steps",
                "cpu_offload_params", "activation_offload", "fwd_prefetch", "weight_dtype", "compute_dtype"):
        if key in cfg:
            require(getattr(point.plan, key) == cfg[key], f"Workload changed: {key}")
    require(point.graph.dims["B"] == cfg["micro_batch_size"] and point.graph.dims["S"] == cfg["seq_len"],
            "Input shape mismatch")
    require(_digest(get("draft")) == baseline["draft"] and _digest(facts) == baseline["facts"]
            and _digest(get("plan")) == baseline["plan"] and get("options") == baseline["options"],
            "Different control inputs")
    decisions = graph["agent_review"]["worksheet"]["decisions"]
    absent = [k for k in decisions if k.startswith("missing_wrapper/")]
    return dict(id=case["id"], mode=case["mode"], cards=case["world_size"], rank=0,
                physical_device=replay.device_id, step=peak["step"], baseline_B=baseline["bytes"],
                reviewed_B=peak["peak_bytes"], phase=peak["phase"], trigger=peak["op"],
                review_status=review["status"], missing_wrappers=len(absent),
                unresolved=len(review["unresolved"]), bundle_sha256=bundle)


def verify(folder):
    frozen = load(folder / "frozen.json")
    for name, digest in frozen.items():
        path = (folder / name).resolve()
        require(path.is_relative_to(folder) and sha(path.read_bytes()) == digest, f"Modified input {name}")
    engine = {k.removeprefix("src/mempred/"): v for k, v in frozen.items()
              if k.startswith("src/mempred/") and k.endswith(".py")}
    require(engine and {p.relative_to(folder / "src/mempred").as_posix()
                        for p in (folder / "src/mempred").rglob("*.py")} == set(engine), "Engine changed")
    sys.path.insert(0, str(folder / "src"))
    controls = load(folder / "baseline/seal.json")
    require(set(controls) == {str(i) for i in range(54, 61)}, "Incomplete controls")
    rows = []
    for key, digest in sorted(controls.items()):
        path = folder / "baseline" / (key + ".json")
        require(sha(path.read_bytes()) == digest, "Control digest mismatch")
        baseline = load(path)
        require(baseline["id"] == int(key), "Control ID mismatch")
        row = verify_one(folder / key, folder / "input", engine, baseline)
        require(row["id"] == int(key), "Wrong reviewed ID")
        rows.append(row)
        print("Verified", key, row["review_status"], flush=True)
    return rows


def score(rows, reference, dest):
    with reference.open(encoding="utf-8-sig") as f:
        refs = {int(row["id"]): row for row in csv.DictReader(f)}
    for row in rows:
        ref = refs[row["id"]]
        require(all(row[k] == int(ref[k]) for k in ("rank", "physical_device", "cards")), "Wrong reference")
        actual = row["snapshot_step3_B"] = int(ref["snapshot_step3_B"])
        for name in ("baseline", "reviewed"):
            row[name + "_error_pct"] = round(100 * (row[name + "_B"] / actual - 1), 6)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for name in ("baseline", "reviewed"):
        errors = [abs(row[name + "_error_pct"]) for row in rows]
        print(name, "MAPE", mean(errors), "max", max(errors), "within5", sum(e <= 5 for e in errors))


if __name__ == "__main__":
    run_dir, reference, dest = [Path(arg).resolve() for arg in sys.argv[1:]]
    score(verify(run_dir), reference, dest)
