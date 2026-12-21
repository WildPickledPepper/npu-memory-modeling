"""Replay pre-run inputs first. Score a frozen table against step-three rank-zero snapshots separately."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/2026-12-18-high-peak-blind"))
from replay_current import check_views
from mempred import (FrameworkSpec, ModelGraphSpec, TrainingPlan, apply_facts, extract_facts, predict,
                     prepare_candidate, prepare_prediction_context)
from mempred.engine import _graph_with_contract
from mempred.framework_spec import _digest, _file
from mempred.source_integrity import read_complete


def read(path):
    return json.loads(path.read_bytes())


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return {int(r["id"]): r for r in csv.DictReader(f)}


def write(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def historical(case, outputs, inputs, tmp):
    work, = outputs.glob(f"skill-eval-r[78]/g*/work/{case['id']}")
    seal = read(work / "prediction/seal.json")
    summary = json.loads(read_complete(work / "prediction/prediction_summary.json",
                                       seal["artifacts_sha256"]["prediction_summary.json"]))
    profile = summary["framework_profile"]
    old = profile["facts"]
    plan = TrainingPlan.from_dict({k: v for k, v in summary["plan_summary"].items()
                                   if k in TrainingPlan.__dataclass_fields__})
    graph = ModelGraphSpec.from_json(work / "graph.json")
    if _digest(graph.to_dict()) != seal["model_graph_sha256"]:
        raise ValueError("Changed graph")
    if _digest(_graph_with_contract(graph, plan, old).to_dict()) != profile["audit"]["graph"]["graph_sha256"]:
        raise ValueError("Changed graph contract")
    edits = 0
    program = profile.get("framework_spec")
    if work.parents[2].name == "skill-eval-r7":
        graph, edits = check_views(graph)
        if program:
            # Keep the reviewed import closure, as in the original R7 replay.
            for name, digest in old["files"].items():
                data = read_complete(_file(inputs, name), digest)
                dest = (tmp / name).resolve()
                if not dest.is_relative_to(tmp.resolve()):
                    raise ValueError("Invalid relative file")
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
            inputs = tmp
    request = dict(old["request"])
    if not request.get("config"):
        request.update(case_index="index/cases_144.json", case_id=case["id"],
                       env_profiles="04_env_specs/env_profiles.json")
    facts = extract_facts(inputs, **request)
    if not old["files"].items() <= facts["files"].items():
        raise ValueError("Changed source evidence")
    spec = FrameworkSpec(program, inputs) if program else None
    ctx = prepare_prediction_context(graph, plan, facts=facts, framework_spec=spec, evidence_root=inputs)
    return ctx, edits


def evaluate(case, ctx, edits, mode):
    rank = case["ranks"].index(0)
    device = case["physical_device_ids"][rank]
    if (ctx.plan.rank, ctx.plan.device_id, ctx.plan.world_size) != (0, device, case["world_size"]):
        raise ValueError("Rank, physical device or world size changed")
    a = prepare_candidate(ctx, rank=0)
    b = prepare_candidate(ctx, {"micro_batch": case["micro_batch_size"]}, rank=0)
    direct = predict(a)
    candidate = predict(b)
    if direct["status"] != "estimated" or candidate["status"] != "estimated":
        raise ValueError(str(direct["unresolved"] + candidate["unresolved"]))
    fields = ("peak_bytes", "cold_bytes", "steady_bytes", "resident_lower_bound", "cpu_memory_bytes",
              "rank_peaks", "peak_attribution")
    if a.plan != b.plan or a.graph != b.graph or any(direct[k] != candidate[k] for k in fields):
        raise ValueError("Candidate differs from baseline")
    evidence = direct["ranks"][0]["evidence"]
    return dict(id=case["id"], mode=mode, cards=a.plan.world_size, rank=0, physical_device=device,
                profile=a.plan.framework_profile, step=a.plan.num_steps, global_batch=a.resolved_config["global_batch"],
                fsdp_mesh_ndim=a.plan.fsdp_mesh_ndim,
                accum=a.plan.grad_accum_steps, index_accum=case["grad_accum_steps"],
                source_cast=evidence.get("optimizer_source", {}).get("effect", ""),
                dropout_sites=len(evidence.get("attention_source", {}).get("after", [])),
                corrected_views=edits, bound_B=a.resident_lower_bound, cold_B=direct["cold_bytes"],
                steady_B=direct["steady_bytes"], peak_B=direct["peak_bytes"],
                op=direct["peak_attribution"]["op"], same_candidate=True)


def run(args):
    inputs = args.outputs / "pre-run-inputs-144"
    cases = read(inputs / "index/cases_144.json")
    if sorted(c["id"] for c in cases) != list(range(1, 145)):
        raise ValueError("Expected 144 distinct training inputs")
    args.dest.mkdir(parents=True, exist_ok=True)
    for case in cases:
        i = case["id"]
        dest = args.dest / f"{i}.json"
        if args.ids and i not in args.ids:
            continue
        if dest.exists():
            raise ValueError(f"Refusing to replace {dest}")
        try:
            with TemporaryDirectory() as tmp:
                if case["model_family"] == "Qwen4":
                    from qwen4 import context
                    ctx = context(case, inputs, args.inventory)
                    row = evaluate(case, ctx, 0, "approximation")
                else:
                    ctx, edits = historical(case, args.outputs, inputs, Path(tmp))
                    row = evaluate(case, ctx, edits, "replay")
            with dest.open("x", encoding="utf-8") as f:
                json.dump(row, f, sort_keys=True)
            print(i, "OK", flush=True)
        except Exception as exc:
            print(i, type(exc).__name__, str(exc)[:400], flush=True)
    if not args.ids:
        freeze(args)


def freeze(args):
    rows = [read(args.dest / f"{i}.json") for i in range(1, 145)]
    if [r["id"] for r in rows] != list(range(1, 145)):
        raise ValueError("Unexpected case order")
    write(args.dest / "predictions.csv", rows)
    digest = sha256((args.dest / "predictions.csv").read_bytes()).hexdigest()
    (args.dest / "predictions.sha256").write_text(digest + "\n", encoding="ascii")


def check_batches(args):
    inputs = args.outputs / "pre-run-inputs-144"
    rows = []
    for case in read(inputs / "index/cases_144.json"):
        i = case["id"]
        facts = extract_facts(inputs, case_index="index/cases_144.json", case_id=i,
                              env_profiles="04_env_specs/env_profiles.json")
        raw = apply_facts({}, facts)
        batch = facts["derived"]["graph:B"]["value"]
        mp = raw.get("tp_size", 1) * raw.get("cp_size", 1) * raw.get("pp_size", 1)
        dp, remainder = divmod(raw["world_size"], mp)
        if remainder:
            raise ValueError(f"Invalid topology in {i}")
        source = ("cli" if "cli:num_microbatches" in facts["derived"] else
                  "fill_drain" if "config:grad_accum_steps" in facts["derived"] else "config")
        rows.append(dict(id=i, cards=raw["world_size"], micro_batch=batch, dp=dp, source=source,
                         index_accum=case["grad_accum_steps"], derived_accum=raw["grad_accum_steps"],
                         global_batch=batch * dp * raw["grad_accum_steps"]))
    write(args.dest / "workload.csv", rows)
    original = table(args.dest / "predictions.csv")
    if len(rows) != 144 or any((r["derived_accum"], r["global_batch"]) !=
                               (int(original[r["id"]]["accum"]), int(original[r["id"]]["global_batch"]))
                               for r in rows):
        raise ValueError("Independent workload extraction disagrees with replay")
    print("All workloads agree. Index differences", [r["id"] for r in rows if r["derived_accum"] != r["index_accum"]])


def score(args):
    source = args.dest / "predictions.csv"
    digest = (args.dest / "predictions.sha256").read_text().strip()
    if sha256(source.read_bytes()).hexdigest() != digest:
        raise ValueError("Predictions changed")
    rows = table(source)
    snapshots = table(args.outputs / "step3-qwen4-check/snapshot_step3_rank0_144.csv")
    if set(rows) != set(snapshots) or len(rows) != 144:
        raise ValueError("Incomplete score table")
    for i, row in rows.items():
        ref = snapshots[i]
        if (row["cards"], row["rank"], row["physical_device"], "3") != (
                ref["world_size"], ref["rank"], ref["physical_device"], ref["step"]):
            raise ValueError(f"Workload mismatch for {i}")
        measured = int(ref["allocated_snapshot_bytes"])
        row.update(model=ref["model"], hardware=ref["hardware"], versions=ref["torch_npu_transformers"],
                   snapshot_step3_B=measured, error_pct=round(100 * (int(row["steady_B"]) / measured - 1), 6))
    write(args.dest / "cases.csv", list(rows.values()))
    for label, subset in [("all", rows.values()), ("replay", [r for r in rows.values() if r["mode"] == "replay"]),
                          ("approximation", [r for r in rows.values() if r["mode"] == "approximation"]),
                          ("four", [r for r in rows.values() if r["cards"] == "4"]),
                          ("single", [r for r in rows.values() if r["cards"] == "1"])]:
        errors = [abs(r["error_pct"]) for r in subset]
        print(label, len(errors), "MAPE", mean(errors), "max", max(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path)
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    parser.add_argument("--inventory", type=Path, default=ROOT / "outputs/batch-consistency-inventory")
    parser.add_argument("--ids", type=int, nargs="+")
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--check-batches", action="store_true")
    args = parser.parse_args()
    (score if args.score else check_batches if args.check_batches else freeze if args.freeze else run)(args)
