"""Replay fixed R13 working copies. Read references only after simulation."""
import csv
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from mempred import extract_facts, prepare_candidate, prepare_prediction_context, predict_rank
from mempred.graph_review import review_graph


def read(path):
    return json.loads(path.read_bytes())


def replay(root, group, i):
    d = root / group / str(i)
    graph, plan, facts, options = [read(d / f"{key}.json") for key in
                                   ("revised", "revised_plan", "facts", "used_options")]
    extra = []
    if any(n["op"] == "grouped_matmul" for b in graph["blocks"] for n in b["ops"]):
        request = facts["request"]
        manifest = read(root / "input" / request["input_manifest"])
        for file in facts["files"]:
            if file.endswith("/fsdp_turbo/fsdp_turbo_config.py"):
                candidate = file.rsplit("/", 1)[0] + "/ops/npu/grouped_matmul.py"
                if candidate in manifest and candidate not in facts["files"]:
                    extra.append(candidate)
        if extra:
            facts = extract_facts(root / "input", **dict(request, sources=request["sources"] + extra))
    ctx = prepare_prediction_context(graph, plan, facts=facts, evidence_root=root / "input")
    point = prepare_candidate(ctx, options, rank=0)
    result = predict_rank(point, rank=0, quick=True)
    audit = result.framework_profile["audit"]
    sheet = review_graph(graph, ctx.plan, ctx.facts, ctx.evidence_root)
    peak = result.steady_peak
    assert peak["step"] == 3 and result.metric_scope == "logical_device_allocated_bytes"
    return dict(id=i, group=group, rank=result.rank, physical_device=result.device_id,
                step=peak["step"], predicted_B=peak["peak_bytes"], trigger=peak["op"],
                phase=peak["phase"], division_events=sum(e["op"].startswith("fsdp.divide.")
                and e["step"] == 3 for e in result.event_table),
                storage_sites=len(audit.get("operator_storage", {}).get("sites", {})),
                conflicts="|".join(k for k in sheet["checks"] if k.startswith("conflict/")),
                extra_source_sha256="|".join(facts["files"][k] for k in extra),
                grad_layout_copies=len(audit.get("operator_storage", {}).get("grad_copies", [])))


def main(root, output):
    if output.exists():
        raise FileExistsError(output)
    rows = []
    for group, ids in read(root / "groups.json").items():
        rows.extend(replay(root, group, i) for i in ids)
        print(group, len(rows), flush=True)
    rows.sort(key=lambda r: r["id"])
    assert [r["id"] for r in rows] == list(range(1, 145))
    with (ROOT / "evidence/2026-12-22-candidate-blind/comparison.csv").open(encoding="utf-8") as f:
        previous = {int(r["id"]): r for r in csv.DictReader(f)}
    for row in rows:
        ref = previous[row["id"]]
        assert all(row[k] == int(ref[k]) for k in ("rank", "physical_device", "step"))
        actual = int(ref["snapshot_step3_B"])
        old = int(ref["reviewed_B"] or ref["diagnostic_B"])
        row.update(previous_purpose=ref["purpose"], old_B=old, snapshot_step3_B=actual,
                   error_pct=round(100 * (row["predicted_B"] / actual - 1), 6))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for k in ("old_B", "predicted_B"):
        errors = [(r[k] - r["snapshot_step3_B"], r["snapshot_step3_B"]) for r in rows
                  if r["previous_purpose"] == "prediction"]
        print(k, len(errors), mean(abs(e) / 2**30 for e, _ in errors),
              mean(100 * abs(e) / actual for e, actual in errors),
              sum(abs(e) * 20 > actual for e, actual in errors))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))
