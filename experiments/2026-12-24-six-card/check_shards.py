"""Post-review regression. Keep the frozen graphs, plans and original predictions intact."""
import csv
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean
import sys

from check_skill import LOCK, DEVICES, read, require, sha

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"src"))
from mempred import prepare_prediction_context, predict_rank
from mempred.review_batch import _engine, _load, _validate_bundle
from mempred.snapshot_replay import SafeSnapshotUnpickler


def simulate(root, group):
    for job in read(root/f"{group}.json")["cases"]:
        case = job["id"]
        folder = root/group/"work/cases"/case
        receipt = read(folder/"prediction/case.json")
        _validate_bundle(folder/"prediction", receipt["bundle"])
        require(sha(folder/"reviewed.json") == receipt["reviewed"], "Changed review")
        graph = read(folder/"reviewed.json")
        graph.pop("agent_review")
        require(graph == read(folder/"graph.json"), "Changed graph")
        _, kw, plan, opts = _load(root/"input", job, {})
        revision = read(root/group/"work/session.json")["revisions"].get(case, {})
        plan.update(revision.get("plan", {}))
        ctx = prepare_prediction_context(graph, plan, **kw)
        require(json.loads(json.dumps(ctx.plan.to_dict())) == read(folder/"plan.json"), "Changed plan")
        for rank, device in enumerate(DEVICES):
            ctx = prepare_prediction_context(graph, dict(plan, rank=rank, device_id=device), **kw)
            result = predict_rank(ctx, opts, rank=rank, quick=True, sensitivity=False)
            pk = result.steady_peak
            require((pk["step"], result.rank, result.device_id) == (3, rank, device), "Scope changed")
            ledger = result.static_ledger
            yield dict(case=case, rank=rank, device=device, step=3, prior_bundle=receipt["bundle"],
                       weights_B=ledger.y1_weight, padding_B=ledger.y7_padding_meta, moments_B=ledger.y3_optimizer,
                       steady_B=ledger.resident_steady_bytes, predicted_B=pk["peak_bytes"], trigger=pk["op"])


def compare(root, raw, evidence, group):
    updated = list(simulate(root, group))
    with (evidence/"review"/f"{group}.csv").open(encoding="utf-8") as stream:
        prior = {(r["case"], int(r["rank"])): r for r in csv.DictReader(stream)}
    folder = raw/("six-card" if group == "A" else "six-card-extended")
    with (evidence/("steps.csv" if group == "A" else "extended/steps.csv")).open(encoding="utf-8") as stream:
        captures = {(r["case"], int(r["rank"])): r for r in csv.DictReader(stream) if r["step"] == "3"}
    require(len(updated) == len(prior), "Incomplete review")
    for row in updated:
        key = row["case"], row["rank"]
        old, cap = prior[key], captures[key]
        path = folder/key[0]/f"rank{key[1]}.pickle"
        require(old["rank0_bundle"] == row["prior_bundle"] and sha(path) == cap["snapshot_sha256"]
                and int(cap["physical_device"]) == int(old["device"]) == row["device"]
                and old["snapshot_B"] == cap["replay_B"], "Mismatched capture")
        with path.open("rb") as f:
            snap = SafeSnapshotUnpickler(f).load()
        blocks = [b for seg in snap["segments"] if seg["device"] == row["rank"]
                  for b in seg["blocks"] if b["state"] == "active_allocated"]
        row.update(end_requested_B=sum(b["requested_size"] for b in blocks),
                   end_allocated_B=sum(b["size"] for b in blocks), before_B=int(old["predicted_B"]),
                   snapshot_B=int(old["snapshot_B"]), engine_sha256=_engine())
    return updated


def report(rows):
    cases = defaultdict(dict)
    for row in rows:
        cases[row["case"]][row["rank"]] = row
    require(all(set(case) == set(range(len(DEVICES))) for case in cases.values()), "Missing ranks")
    def spread(case, field):
        return case[0][field] - case[5][field]

    for field in ("before_B", "predicted_B", "snapshot_B", "steady_B", "end_requested_B", "end_allocated_B"):
        def winners(case):
            high = max(r[field] for r in case.values())
            return tuple(i for i, r in case.items() if r[field] == high)
        print(field, Counter(winners(case) for case in cases.values()))
    print("End requested minus modeled steady bytes", Counter(r["end_requested_B"]-r["steady_B"] for r in rows))
    for field in ("before_B", "predicted_B"):
        print(field, "MAPE", mean(100*abs(r[field]/r["snapshot_B"]-1) for r in rows),
              "rank 0-5 gap MAE MiB", mean(abs(spread(c, field)-spread(c, "snapshot_B"))
                                          for c in cases.values())/2**20)


if __name__ == "__main__":
    root, raw, evidence, dest = map(Path, sys.argv[1:])
    require(sha(root/"lock.json") == LOCK, "Changed experiment")
    for name, digest in read(root/"lock.json").items():
        require(sha(root/name) == digest, "Changed frozen inputs")
    results = []
    for group in "ABC":
        results.extend(compare(root.resolve(), raw, evidence, group))
        print("Replayed", group, flush=True)
    report(results)
    with dest.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
