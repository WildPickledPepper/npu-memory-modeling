"""Re-extract facts and compare effective training events to the sealed graph on rank zero."""
import csv
import hashlib
import json
from replay_current import EVIDENCE, ROOT, INPUTS, FrameworkSpec, ModelGraphSpec, TrainingPlan, _digest, _graph_with_contract
from mempred.engine import run_prediction
from mempred.facts import extract_facts


def predict(row):
    run = ROOT / f"outputs/skill-eval-r8/g{int(row['group']):02d}/work/{row['id']}"
    raw = (run / "prediction/prediction_summary.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["summary_sha256"]:
        raise ValueError(f"Sealed prediction changed for {row['id']}")
    original = json.loads(raw)
    profile = original["framework_profile"]
    graph = ModelGraphSpec.from_json(run / "graph.json")
    plan = TrainingPlan.from_dict({k: v for k, v in original["plan_summary"].items()
                                   if k in TrainingPlan.__dataclass_fields__})
    old = profile["facts"]
    if _digest(_graph_with_contract(graph, plan, old).to_dict()) != profile["audit"]["graph"]["graph_sha256"]:
        raise ValueError(f"Graph changed for {row['id']}")
    facts = extract_facts(INPUTS, **old["request"])
    if any(facts["files"].get(k) != v for k, v in old["files"].items()):
        raise ValueError(f"Source evidence changed for {row['id']}")
    data = profile.get("framework_spec")
    spec = FrameworkSpec(data, INPUTS) if data else None
    result = run_prediction(graph, plan, framework_spec=spec, facts=facts, evidence_root=INPUTS)
    if result.rank != int(row["rank"]) or result.device_id != int(row["physical_device"]):
        raise ValueError("Rank or physical device mismatch")
    audit = result.framework_profile["audit"]
    changes = {r["mutation"]: r.get("delta_bytes") for r in audit["release_impact"]}
    return dict(id=row["id"], rank=result.rank, device=result.device_id,
                main_grad=audit.get("optimizer_source", {}).get("effect"),
                dropout_sites=len(audit.get("attention_source", {}).get("after", [])),
                no_dropout_delta_bytes=changes.get("omit_attention_dropout"),
                original_optimizer_delta_bytes=changes.get("restore_optimizer_events"),
                peak_bytes=result.steady_peak["peak_bytes"], trigger=result.steady_peak["op"])


def main():
    with (EVIDENCE / "cases.csv").open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if "mindspeed" in r["batch"].lower()]
    if not rows:
        raise ValueError("Missing evaluation rows")
    results = [predict(row) for row in rows]
    for row, item in zip(rows, results):
        item["measured_bytes"] = int(row["measured_bytes"])
        item["error_pct"] = 100 * (item["peak_bytes"] / item["measured_bytes"] - 1)
    out = ROOT / "outputs/source-events-review/mindspeed.csv"
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    errors = [abs(r["error_pct"]) for r in results]
    print(f"{len(results)} predictions, MAPE {sum(errors)/len(errors):.4f}%, max {max(errors):.4f}%")


if __name__ == "__main__":
    main()
