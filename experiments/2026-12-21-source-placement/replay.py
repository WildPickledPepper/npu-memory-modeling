"""Separate source-driven placement replay and scoring, using retained global graphs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from mempred import (FrameworkSpec, ModelGraphSpec, TrainingPlan, extract_facts, predict,
                     prepare_candidate, prepare_prediction_context)
from mempred.framework_spec import _digest
from mempred.source_integrity import read_complete


def read(path):
    return json.loads(path.read_bytes())


def write(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_one(inputs, case, group, steps=3):
    i = case["id"]
    work, = inputs.parent.glob(f"skill-eval-r8/g*/work/{i}")
    seal = read(work / "prediction/seal.json")
    graph = ModelGraphSpec.from_json(work / "graph.json")
    if _digest(graph.to_dict()) != seal["model_graph_sha256"]:
        raise ValueError(f"Changed model graph for {i}")
    facts = extract_facts(inputs, case_index="index/cases_144.json", case_id=i,
                          env_profiles="04_env_specs/env_profiles.json")
    plan = dict(rank=0, device_id=case["physical_device_ids"][case["ranks"].index(0)], num_steps=steps)
    program = None
    if group == "DeepSpeed":
        # The trainer supplies AdamW with both fusion and foreach disabled.
        trainer = case["train_script_path"]
        text = read_complete(inputs / trainer, facts["files"][trainer]).decode("utf-8")
        if "AdamW(" not in text or "foreach=False,fused=False" not in text.replace(" ", ""):
            raise ValueError("Check actual AdamW implementation")
        plan.update(optimizer="adamw_single")
    if group == "Core":
        # Preserve the rank-local placement, reviewed event program and its bound step count.
        original = json.loads(read_complete(work / "prediction/prediction_summary.json",
                                           seal["artifacts_sha256"]["prediction_summary.json"]))
        plan = TrainingPlan.from_dict({k: v for k, v in original["plan_summary"].items()
                                       if k in TrainingPlan.__dataclass_fields__})
        profile = original["framework_profile"]
        if profile.get("framework_spec"):
            program = FrameworkSpec(profile["framework_spec"], inputs)
        facts = extract_facts(inputs, **profile["facts"]["request"])
        if not profile["facts"]["files"].items() <= facts["files"].items():
            raise ValueError("Changed framework source")
    ctx = prepare_prediction_context(graph, plan, facts=facts, evidence_root=inputs, framework_spec=program)
    point = prepare_candidate(ctx, rank=0)
    result = predict(point)
    rules = result["ranks"][0]["evidence"]["execution_rules"]["rules"]
    expected = {"FSDP1": "flat_handle", "Core": "gradient_layout", "DeepSpeed": "zero_bucket"}[group]
    if expected not in rules or point.plan.rank != 0 or point.plan.world_size != case["world_size"]:
        raise ValueError(f"Missing {expected} or topology mismatch for {i}")
    if group == "FSDP1" and rules["runtime"] != "FSDP1Runtime":
        raise ValueError("Expected FSDP1 runtime")
    layout = rules[expected]
    nearest = result["nearest_workspace"] or {}
    return dict(id=i, family=group, rank=0, physical_device=point.plan.device_id, cards=point.plan.world_size,
                step=point.plan.num_steps, runtime=rules["runtime"], version=layout["version"],
                strategy=point.plan.sharding_strategy, root=point.plan.fsdp_root_unit,
                reshard=point.plan.reshard_after_forward if group == "FSDP1" else None,
                flat_alignment=point.plan.fsdp_flat_alignment, bucket_lifetime=layout.get("lifetime"),
                bucket_elements=layout.get("elements"), main_grad=point.plan.main_grad_dtype,
                lower_bound_B=point.resident_lower_bound, steady_B=result["steady_bytes"],
                nearest_workspace=nearest.get("name"), extra_to_exceed_B=nearest.get("additional_bytes_to_exceed"),
                all_steps_peak_B=result["peak_bytes"], trigger=result["peak_attribution"]["op"],
                rules_sha256=result["resolved_config"]["execution_sha256"])


def run(dest):
    inputs = ROOT / "outputs/pre-run-inputs-144"
    cases = read(inputs / "index/cases_144.json")
    dest.mkdir(parents=True, exist_ok=False)
    rows = []
    for case in cases:
        if case["mode"] in ("full1", "grad1"):
            group = "FSDP1"
        elif case["mode"] in ("zero1", "zero2", "zero3"):
            group = "DeepSpeed"
        elif "mindspeed" in case["batch"].lower():
            group = "Core"
        else:
            continue
        rows.append(run_one(inputs, case, group))
        print(case["id"], group, flush=True)
    if len(rows) != 25 or len({r["id"] for r in rows}) != 25:
        raise ValueError("Incomplete framework cohort")
    write(dest / "predictions.csv", rows)
    digest = hashlib.sha256((dest / "predictions.csv").read_bytes()).hexdigest()
    (dest / "predictions.sha256").write_text(digest + "\n", encoding="ascii")


def score(dest):
    digest = (dest / "predictions.sha256").read_text().strip()
    rows = list(csv.DictReader(read_complete(dest / "predictions.csv", digest).decode().splitlines()))
    with (ROOT / "evidence/2026-12-21-prediction-consistency/cases.csv").open(encoding="utf-8") as f:
        refs = {r["id"]: r for r in csv.DictReader(f)}
    for row in rows:
        old = refs[row["id"]]
        if any(old[k] != row[k] for k in ("rank", "physical_device", "cards")):
            raise ValueError("Mismatched rank, device or world size")
        actual = int(old["snapshot_step3_B"])
        row.update(hardware=old["hardware"], snapshot_step3_B=actual, previous_B=old["steady_B"],
                   previous_step=old["step"], previous_error_pct=old["error_pct"],
                   error_pct=round(100 * (int(row["steady_B"]) / actual - 1), 6))
    write(dest / "comparison.csv", rows)
    for family in ("FSDP1", "DeepSpeed", "Core"):
        subset = [r for r in rows if r["family"] == family]
        print(family, len(subset), *[sum(abs(float(r[k])) for r in subset) / len(subset)
                                     for k in ("previous_error_pct", "error_pct")])


def control(dest):
    inputs = ROOT / "outputs/pre-run-inputs-144"
    cases = {str(row["id"]): row for row in read(inputs / "index/cases_144.json")}
    rows = []
    with (dest / "comparison.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["step"] == row["previous_step"]:
                continue
            trial = run_one(inputs, cases[row["id"]], row["family"], int(row["previous_step"]))
            if str(trial["step"]) != row["previous_step"] or trial["rules_sha256"] != row["rules_sha256"]:
                raise ValueError(f"Different runtime or steps in {row['id']}")
            rows.append(dict(id=row["id"], family=row["family"], rank=row["rank"],
                             physical_device=row["physical_device"], old_step=row["previous_step"],
                             new_step=row["step"], control_B=trial["steady_B"], steady_B=row["steady_B"],
                             delta_B=int(row["steady_B"]) - trial["steady_B"]))
    write(dest / "step-control.csv", rows)
    print(len(rows), "step-count controls,", sum(r["delta_B"] != 0 for r in rows), "changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path)
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--control", action="store_true")
    args = parser.parse_args()
    (score if args.score else control if args.control else run)(args.dest)
