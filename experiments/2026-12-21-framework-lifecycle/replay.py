"""Post-review replay of the two hook paths, preserving the original sealed inputs."""
import argparse
import csv
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments/2026-12-21-prediction-consistency")]
from qwen4 import context
from mempred import prepare_candidate, predict
from mempred.engine import _simulate_events
from mempred.source_integrity import read_complete


def source_order(ctx, case):
    """Manually separate the three model calls that the historical approximation merged."""
    graph = deepcopy(ctx.graph)
    source = case["model_source_paths"][1]
    code = read_complete(ctx.evidence_root / source, ctx.facts["files"][source]).decode("utf-8")
    lookup = code.index("inputs_embeds = self.get_input_embeddings()(input_ids)")
    code.index('mm_encoder_outputs["image"] = self.get_image_features(', lookup)
    visual, embedding = graph["blocks"][:2]
    word, merge = embedding["ops"]
    graph["blocks"][:2] = [
        dict(name="lookup", wrap_unit=embedding["wrap_unit"], inputs=word["inputs"],
             outputs=word["outputs"], ops=[word]),
        visual,
        dict(name="merge", inputs=merge["inputs"], outputs=merge["outputs"], ops=[merge]),
    ]
    head = graph["blocks"][-1]
    if head["ops"][0]["op"] == "linear":
        # The dense projection returns logits to its caller. Only the chunked branch
        # evaluates the loss inside the wrapped head.
        code.index("loss = self.loss_function(", code.index("logits = self.lm_head(hidden_states)", lookup))
        proj = head["ops"][0]
        loss_inputs = [proj["outputs"][0], "labels"]
        graph["blocks"][-1:] = [
            dict(name="project", wrap_unit=head["wrap_unit"], inputs=proj["inputs"],
                 outputs=proj["outputs"], ops=[proj]),
            dict(name="loss", is_loss_block=True, inputs=loss_inputs, outputs=head["outputs"],
                 ops=[dict(id="ce", op="cross_entropy", inputs=loss_inputs, outputs=head["outputs"])]),
        ]
    return replace(ctx, graph=graph, _cache={}, _traces={})


def write(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(dest):
    inputs = ROOT / "outputs/pre-run-inputs-144"
    inventory = ROOT / "outputs/batch-consistency-inventory"
    cases = json.loads((inputs / "index/cases_144.json").read_bytes())
    dest.mkdir(parents=True, exist_ok=False)
    records = []
    for case in cases:
        if case["model_family"] != "Qwen4":
            continue
        point = prepare_candidate(source_order(context(case, inputs, inventory), case), rank=0)
        summary = predict(point)
        row = point._ranks[0]
        graph, plan, program, profile = row.inputs
        audit = profile["audit"]
        policy = audit["execution_rules"]
        rules = policy["rules"]
        assert rules.get("methods") and plan.num_steps == 3 and plan.rank == 0
        # Control: same graph, mesh and plan. Disable only the lifecycle overlay.
        _, _, control = _simulate_events(graph, plan, program, audit["backend"], layout=row.layout)
        memory, _, full = _simulate_events(graph, plan, program, audit["backend"], layout=row.layout, execution=rules)
        peak = full.steady_peak
        assert peak["peak_bytes"] == summary["steady_bytes"]
        assert full.final_resident_bytes == row.ledger.resident_steady_bytes
        # Inspect allocations at the modeled peak, not just the peak total.
        live = [block for block in memory.blocks if block.born_event <= peak["event_id"] <= block.last_event]
        carry = sum(b.nbytes for b in live if b.name.startswith("fsdp.foreach_reduce.")
                    and memory.events[b.born_event].microbatch < peak["microbatch"])
        prefetch = sum(b.nbytes for b in live if b.name.startswith("fsdp.prefetch.")
                       and memory.events[b.born_event].phase == "forward" and peak["phase"] == "backward")
        retained = [e for e in full.rows if e["op"] == "fsdp.retain_reduce_scatter_state" and e["step"] == 3]
        record = dict(id=case["id"], rank=0, device=plan.device_id, step=3, torch=rules["torch"],
                      schedule=rules["prefetch"], retained=len(retained), control_B=control.steady_peak["peak_bytes"],
                      steady_B=peak["peak_bytes"], trigger=peak["op"], microbatch=peak["microbatch"],
                      cross_microbatch_B=carry, forward_prefetch_B=prefetch, rules_sha256=policy["sha256"])
        records.append(record)
        print(record, flush=True)
        (dest / f"{case['id']}.json").write_text(json.dumps(dict(policy=policy, peak=peak,
            evidence=profile["facts"]["files"]), indent=2), encoding="utf-8")
    assert len(records) == 7
    write(dest / "predictions.csv", records)
    digest = hashlib.sha256((dest / "predictions.csv").read_bytes()).hexdigest()
    (dest / "predictions.sha256").write_text(digest + "\n", encoding="ascii")


def score(dest):
    digest = (dest / "predictions.sha256").read_text().strip()
    raw = read_complete(dest / "predictions.csv", digest)
    rows = list(csv.DictReader(raw.decode().splitlines()))
    with (ROOT / "evidence/2026-12-21-prediction-consistency/cases.csv").open(encoding="utf-8") as f:
        baseline = {row["id"]: row for row in csv.DictReader(f)}
    for row in rows:
        old = baseline[row["id"]]
        assert (row["rank"], row["device"], row["step"]) == (old["rank"], old["physical_device"], old["step"])
        actual = int(old["snapshot_step3_B"])
        row.update(previous_B=old["steady_B"], snapshot_B=actual,
                   error_pct=round(100 * (int(row["steady_B"]) / actual - 1), 6))
    write(dest / "comparison.csv", rows)
    print("MAPE", sum(abs(row["error_pct"]) for row in rows) / len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    (score if args.score else run)(args.dest)
