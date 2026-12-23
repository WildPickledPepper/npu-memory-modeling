"""Replay R12 working copies with the current engine. Never bind or seal a new review."""
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from mempred import prepare_prediction_context, prepare_candidate, predict_rank
from mempred.graph_review import review_graph


def replay(root, group, index):
    directory = root / group / str(index)

    def get(name):
        return json.loads((directory / (name + ".json")).read_bytes())

    raw, original = get("revised"), get("draft")
    evidence = dict(facts=get("facts"), evidence_root=root / "input")
    base = prepare_prediction_context(original, get("plan"), **evidence)
    ctx = prepare_prediction_context(raw, get("revised_plan"), **evidence)
    sheet = review_graph(raw, ctx.plan, ctx.facts, ctx.evidence_root, draft=original, draft_plan=base.plan)
    point = prepare_candidate(ctx, get("used_options"), rank=0)
    start = perf_counter()
    result = predict_rank(point, rank=0, sensitivity=False)
    elapsed = perf_counter() - start
    previous = get("prediction/prediction_summary")
    keys = ("step", "peak_bytes", "op", "phase")
    same = all(previous[phase][k] == getattr(result, phase)[k]
               for phase in ("cold_peak", "steady_peak") for k in keys)
    old = get("final-checks")["decisions"]
    pending = [key for key in sheet["checks"] if old.get(key, {}).get("status") == "unresolved"
               and key.startswith(("missing_", "conflict/", "replacement/", "override/"))]
    return dict(id=index, group=group, same_peaks=same, pending="|".join(pending),
                replacements=sum(k.startswith("replacement/") for k in sheet["checks"]),
                implementation=sheet["dependencies"].get("implementation", ""),
                primary_s=round(elapsed, 5))


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    groups = json.loads((root / "groups.json").read_bytes())
    rows = []
    for group, ids in groups.items():
        for i in ids:
            rows.append(replay(root, group, i))
        print(group, len(rows), flush=True)
    assert sorted(r["id"] for r in rows) == list(range(1, 145))
    with Path(sys.argv[2]).open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    changed = [r["id"] for r in rows if not r["same_peaks"]]
    if changed:
        raise ValueError(f"Changed peaks: {changed}")
