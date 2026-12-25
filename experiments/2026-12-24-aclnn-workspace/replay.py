"""Offline metadata verification and retrospective rank-0 replay. Does not update seals."""
import csv
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"src"))
from mempred import ModelGraphSpec, TrainingPlan, run_prediction
from mempred.matmul_workspace import lookup_linear, validate_cache

EVIDENCE = ROOT/"evidence/2026-12-24-aclnn-workspace"


def read(path):
    return json.loads(path.read_bytes())


def verify(profile):
    validate_cache(profile)
    cache = profile["aclnn_matmul"]
    data = read(EVIDENCE/"isolated.json")
    assert data["hardware"] == "Ascend" + profile["hardware"]
    assert data["torch_npu"] == profile["torch_npu"] and data["hf32"] is False
    for row in data["cases"]:
        m, k, n = (row[key] for key in ("m", "k", "n"))
        sig = dict(cache["environment"], op="linear", layout="ND", dtype="bf16",
                   inputs=[[1, m, k]], input_dtypes=["bf16"], params=[[n, k]],
                   grad_targets=["weight"], input_grad=True)
        inputs = cache["queries"]
        df = inputs[f"bf16 0 2 {n} {k} 1 {m} {k}"]
        dw = inputs[f"bf16 0 1 {m} {n} {m} {k}"]
        dx = inputs[f"bf16 0 0 {n} {k} 1 {m} {n}"]
        allocations = [2*m*n, df, 2*k*n, dw, 2*m*k, dx]
        assert row["allocations_B"] == [size for size in allocations if size]
        fw = lookup_linear(dict(sig, phase="forward"), cache)
        bw = lookup_linear(dict(sig, phase="backward"), cache)
        assert fw["bytes"] == df
        assert 2*k*n + 2*m*k + bw["bytes"] == max(2*k*n + dw, 2*k*n + 2*m*k + dx)


def replay(root, profile):
    base = {k: v for k, v in profile.items() if k != "aclnn_matmul"}
    for group in "ABC":
        reference = ROOT/f"evidence/2026-12-24-six-card/review/{group}.csv"
        with reference.open(encoding="utf8") as f:
            records = [r for r in csv.DictReader(f) if r["rank"] == "0"]
        for record in records:
            case = record["case"]
            path = root/group/"work/cases"/case
            graph = ModelGraphSpec.from_json(path/"graph.json")
            fields = read(path/"plan.json")
            plan = TrainingPlan.from_dict({k: v for k, v in fields.items() if k in TrainingPlan.__dataclass_fields__})
            assert plan.rank == 0 and plan.num_steps == 3 and plan.world_size == 6
            before, after = [run_prediction(graph, plan, hardware_profile=cfg, quick=True)
                             for cfg in (base, profile)]
            sites = [i for i in after.framework_profile["audit"]["peak_impact"]
                     if i.get("signature", {}).get("op") == "linear"]
            ref = int(record["counter_B"])
            a, b = before.steady_peak, after.steady_peak
            yield dict(case=case, rank=0, device=record["device"], step=3, linear_sites=len(sites),
                       matched=sum(i["reason"].startswith("aclnnMatmulGet") for i in sites),
                       before_B=a["peak_bytes"], after_B=b["peak_bytes"], counter_B=ref,
                       before_op=a["op"], after_op=b["op"],
                       before_pct=round(100*(a["peak_bytes"]/ref-1), 5),
                       after_pct=round(100*(b["peak_bytes"]/ref-1), 5))


if __name__ == "__main__":
    profile = read(EVIDENCE/"profile.json")
    verify(profile)
    rows = list(replay(Path(sys.argv[1]), profile))
    with Path(sys.argv[2]).open("x", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print([mean(abs(r[key]) for r in rows) for key in ("before_pct", "after_pct")])
