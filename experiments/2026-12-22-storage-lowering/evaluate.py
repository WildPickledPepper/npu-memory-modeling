"""Inventory aggregate nodes and run a diagnostic with the indexed trainer's actual loss."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from mempred import extract_facts, predict_rank, prepare_prediction_context


def load(path):
    return json.loads(path.read_bytes())


def save(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def evaluate(root, dest):
    dest.mkdir(parents=True, exist_ok=True)
    groups = load(root / "groups.json")
    aggregates = defaultdict(Counter)
    manifest = load(root / "input/manifests/sha256_manifest.json")
    rows = []
    for group, ids in groups.items():
        for i in ids:
            d = root / group / str(i)
            for stage in ("draft", "revised"):
                graph = load(d / (stage + ".json"))
                for block in graph["blocks"]:
                    for node in block["ops"]:
                        name = node["op"]
                        if name == "custom_op":
                            name += "/" + node["id"].split(".")[-1]
                        aggregates[stage, name][i] += 1
            plan, facts, options = (load(d / f"{name}.json") for name in ("revised_plan", "facts", "used_options"))
            request = facts["request"]
            cfg = load(root / "input" / request["config"])
            extra = []
            for path in facts["files"]:
                if path.endswith("/fsdp_turbo/fsdp_turbo_config.py"):
                    folder = path.rsplit("/", 1)[0]
                    for suffix in ("ops/npu/grouped_matmul.py", "ops/triton/chunkloss_cce_kernels.py"):
                        candidate = f"{folder}/{suffix}"
                        if candidate in manifest and candidate not in facts["files"]:
                            extra.append(candidate)
            if extra:
                facts = extract_facts(root / "input", **dict(request, sources=request["sources"] + extra))
            # The original experiment supplied a token-tile approximation. Remove it
            # only when the trainer itself selects chunk loss. Never edit the archive.
            old_tile = options.pop("loss_tile_tokens", None) if cfg.get("enable_chunk_loss") else None
            ctx = prepare_prediction_context(graph, plan, facts=facts, evidence_root=root / "input")
            result = predict_rank(ctx, options, rank=0, quick=True)
            rule = result.framework_profile["audit"].get("tile_schedule", {})
            if old_tile and not rule:
                raise ValueError(f"No indexed replacement for token tiling in {i}")
            peak = result.steady_peak
            assert peak["step"] == 3 and result.metric_scope == "logical_device_allocated_bytes"
            rows.append(dict(id=i, rank=result.rank, physical_device=result.device_id, step=peak["step"],
                             predicted_B=peak["peak_bytes"], trigger=peak["op"], phase=peak["phase"],
                             previous_token_tile=old_tile, vocab_tile=rule.get("tile_vocab"),
                             buffers=rule.get("buffers"), kernel_sha256=rule.get("sha256")))
        print(group, len(rows), flush=True)
    rows.sort(key=lambda r: r["id"])
    assert [r["id"] for r in rows] == list(range(1, 145))
    save(dest / "inventory.csv", [dict(stage=s, operation=k, cases=len(c), sites=sum(c.values()))
                                  for (s, k), c in sorted(aggregates.items())])
    with (ROOT / "evidence/2026-12-22-event-regression/comparison.csv").open(encoding="utf8") as f:
        previous = {int(r["id"]): r for r in csv.DictReader(f)}
    for r in rows:
        ref = previous[r["id"]]
        assert all(r[k] == int(ref[k]) for k in ("rank", "physical_device", "step"))
        measured = int(ref["snapshot_step3_B"])
        r.update(previous_B=int(ref["predicted_B"]), snapshot_step3_B=measured,
                 previous_purpose=ref["previous_purpose"], error_pct=round(100 * (r["predicted_B"]/measured-1), 6))
    save(dest / "comparison.csv", rows)


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))
