"""Compare isolated operator records with the matmul-only baseline, offline."""
import csv
import json
from pathlib import Path
import sys
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"src"))
from mempred import ModelGraphSpec, TrainingPlan, run_prediction


def replay(root):
    profile = json.loads((ROOT/"evidence/2026-12-24-a2-operators/profile.json").read_bytes())
    baseline = {k: v for k, v in profile.items() if k != "aclnn_ops"}
    for group in "ABC":
        with (ROOT/f"evidence/2026-12-24-six-card/review/{group}.csv").open(encoding="utf8") as f:
            refs = list(csv.DictReader(f))
        for ref in refs:
            case, rank = ref["case"], int(ref["rank"])
            folder = root/group/"work/cases"/case
            graph = ModelGraphSpec.from_json(folder/"graph.json")
            raw = json.loads((folder/"plan.json").read_bytes())
            raw.update(rank=rank, device_id=int(ref["device"]))
            plan = TrainingPlan.from_dict({k: v for k, v in raw.items() if k in TrainingPlan.__dataclass_fields__})
            before, after = [run_prediction(graph, plan, hardware_profile=p, quick=True) for p in (baseline, profile)]
            a, b = before.steady_peak, after.steady_peak
            assert a["step"] == b["step"] == int(ref["step"]) == 3
            counter = int(ref["counter_B"])
            yield dict(case=case, rank=rank, device=plan.device_id, step=3, counter_B=counter,
                       before_B=a["peak_bytes"], after_B=b["peak_bytes"],
                       before_op=a["op"], after_op=b["op"],
                       before_pct=round(100*(a["peak_bytes"]/counter-1), 5),
                       after_pct=round(100*(b["peak_bytes"]/counter-1), 5))


if __name__ == "__main__":
    rows = list(replay(Path(sys.argv[1])))
    with Path(sys.argv[2]).open("x", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for selected in (rows, [r for r in rows if r["rank"] == 0]):
        print(len(selected), [mean(abs(r[k]) for r in selected) for k in ("before_pct", "after_pct")])
