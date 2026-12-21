"""Review-only replay. Preserve the sealed model, schedule, plan inputs and measurements."""
from copy import deepcopy
from dataclasses import replace
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from mempred.config import TrainingPlan
from mempred.engine import _graph_with_contract, _simulate_events
from mempred.framework_spec import FrameworkSpec, _digest
from mempred.execution_policy import resolve_execution
from mempred.source_integrity import read_complete
from mempred.ir import ModelGraphSpec

EVIDENCE = ROOT / "evidence" / Path(__file__).parent.name
INPUTS = ROOT / "outputs/pre-run-inputs-144"


def alternative(graph, plan, spec, backend, facts):
    """Source-motivated alternatives. Never replace an original reviewed event program in place."""
    if plan.framework_profile.startswith("custom:fsdp1_"):
        # In the supplied trainer each decoder layer is wrapped, then the remaining model.
        trainer = facts["request"]["trainer"]
        source = read_complete(INPUTS / trainer, facts["files"][trainer])
        if b"FSDP(layer," not in source or b"FSDP(model," not in source:
            raise ValueError(f"Check wrapping policy in {trainer}")
        raw = graph.to_dict()
        for p in raw["manifest"]["parameters"]:
            if not p["module_group"].startswith("layer."):
                p["module_group"] = "root"
        for block in raw["blocks"]:
            unit = block.get("wrap_unit")
            if unit and not unit.startswith("layer."):
                block["wrap_unit"] = "root"
        graph = ModelGraphSpec.from_dict(raw)
        plan = replace(plan, framework_profile="pytorch_2.10_fsdp1", sharding_strategy="fsdp1",
                       fsdp_root_unit="root", runtime_spec=None)
        spec = None
        change = "fsdp1_flat_root"
    elif (spec and plan.main_grad_dtype == "fp32" and "megatron" in plan.runtime_spec.framework.lower()
          and plan.effective_persistent_grad_buffer):
        # Core optimizer uses .float() on a tensor or a slice already stored in FP32.
        data = deepcopy(spec.data)
        for event in data["rules"]["before_optimizer"]:
            if (event["action"] == "allocate" and event.get("category") == "gradient"
                    and event["dtype"] == "fp32"):
                event.update(action="alias", source="main_grad")
                for key in ("bytes", "category", "dtype"):
                    del event[key]
        if data == spec.data:
            return "", ""
        spec = FrameworkSpec(data, INPUTS)
        change = "main_grad_alias"
    else:
        return "", ""
    _, _, sweep = _simulate_events(graph, plan, spec, backend)
    return change, sweep.steady_peak["peak_bytes"]


def replay(row):
    work = ROOT / f"outputs/skill-eval-r8/g{int(row['group']):02d}/work/{row['id']}"
    raw = (work / "prediction/prediction_summary.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["summary_sha256"]:
        raise ValueError(f"Summary changed: {work}")
    original = json.loads(raw)
    profile = original["framework_profile"]
    facts = profile["facts"]
    plan = TrainingPlan.from_dict({k: v for k, v in original["plan_summary"].items()
                                   if k in TrainingPlan.__dataclass_fields__})
    data = profile.get("framework_spec")
    spec = FrameworkSpec(data, INPUTS) if data else None
    graph = _graph_with_contract(ModelGraphSpec.from_json(work / "graph.json"), plan, facts)
    if _digest(graph.to_dict()) != profile["audit"]["graph"]["graph_sha256"]:
        raise ValueError(f"Graph changed: {work}")
    notes = []
    plan = resolve_execution(plan, graph.manifest, facts, INPUTS, notes)
    memory, ledger, sweep = _simulate_events(graph, plan, spec, profile["audit"]["backend"])
    notes.extend(n for n in memory.backend.assumptions if "Assumed ACLNN" in n)
    peak = sweep.steady_peak
    change, changed_peak = alternative(graph, plan, spec, profile["audit"]["backend"], facts)
    return dict(alternative=change, alternative_bytes=changed_peak, id=row["id"], rank=plan.rank, device_id=plan.device_id,
                sealed_bytes=original["steady_peak"]["peak_bytes"], replay_bytes=peak["peak_bytes"],
                resident_bytes=ledger.resident_steady_bytes, op=peak["op"], assumptions=" | ".join(notes))


def main():
    with (EVIDENCE / "cases.csv").open(encoding="utf-8-sig") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["id"]))
    results = [replay(row) for row in rows]
    for row, result in zip(rows, results):
        measured = int(row["measured_bytes"])
        result.update(measured_bytes=measured,
                      error_pct=round(100 * (result["replay_bytes"] / measured - 1), 6))
    print(len(results), "replayed,", sum(r["sealed_bytes"] != r["replay_bytes"] for r in results),
          "changed, MAPE", sum(abs(r["error_pct"]) for r in results) / len(results))
    with (EVIDENCE / "post_review.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
