"""Post-review replay using the current engine and only the original workload requests."""
import csv
from pathlib import Path
import sys

from control import LOCK, load, require, sha

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"src"))
from mempred import prepare_candidate, predict_rank
from mempred.review_batch import _load, _engine


def replay(root):
    require(sha(root/"lock.json") == LOCK, "Unknown input package")
    lock = load(root/"lock.json")
    for name, digest in lock.items():
        if name.startswith(("input/", "manifests/")):
            require(sha(root/name) == digest, f"Changed input {name}")
    rows = []
    for group in ("g03", "g08", "g10"):
        for job in load(root/"manifests"/f"{group}.json")["cases"]:
            i = job["id"]
            if i not in (33, 35, 37, 38, 140):
                continue
            ctx, _, _, options = _load(root/"input", job, {})
            point = prepare_candidate(ctx, options, rank=0)
            result = predict_rank(point, rank=0, quick=True, sensitivity=False)
            pk = result.steady_peak
            require(pk["step"] == 3 and result.metric_scope == "logical_device_allocated_bytes", "Scope")
            events = [e for e in result.event_table if e["step"] == 3 and e["microbatch"] == 1]
            ops = [e["op"] for e in events]
            if i == 140:
                sizes = {e["op"]: e["alloc_bytes"] for e in events}
                require(point.plan.sequence_parallel and point.plan.tp_size == point.plan.cp_size == 2, "SP")
                require(sizes["sp.reduce_scatter.embed_tokens.embedding"] == 1024**2
                        and sizes["sp.reduce_scatter.layer.0.linear_proj"] == 1024**2
                        and sizes["layer.0.linear_proj"] == 2*1024**2
                        and sizes["sp.reduce_scatter.dx.layer.0.linear_qkv"] == 1024**2
                        and "sp.all_gather.dw.layer.0.linear_qkv" in ops
                        and "cp.all_to_all.layer.0.flash.out" in ops
                        and "tp.all_reduce.layer.0.linear_proj" not in ops, "Sequence communication")
            else:
                reshard = i in (35, 37)
                require(point.plan.fsdp_root_unit == "embed_tokens"
                        and point.plan.fsdp_root_reshard_after_forward is reshard, "Parent registration")
                require(ops.count("fsdp.all_gather.embed_tokens") == 1 + reshard
                        and ops.count("fsdp.reduce_scatter.embed_tokens") == 1
                        and ops.index("embed_tokens.embedding.backward") < ops.index("fsdp.reshard_bwd.embed_tokens")
                        and "fsdp.prefetch.embed_tokens" not in ops, "Parent hooks")
                if reshard:
                    head = max(e["event_id"] for e in events if e["module"] == "lm_head" and e["phase"] == "forward")
                    require(head < next(e["event_id"] for e in events if e["op"] == "fsdp.reshard.embed_tokens"),
                            "Premature parent release")
            rows.append(dict(id=i, rank=result.rank, physical_device=result.device_id, cards=point.plan.world_size,
                             step=pk["step"], root=point.plan.fsdp_root_unit,
                             root_reshard=point.plan.fsdp_root_reshard_after_forward,
                             sequence_parallel=point.plan.sequence_parallel, peak_B=pk["peak_bytes"],
                             trigger=pk["op"], engine_sha256=_engine()))
    require(sorted(r["id"] for r in rows) == [33, 35, 37, 38, 140], "Incomplete replay")
    return sorted(rows, key=lambda r: r["id"])


if __name__ == "__main__":
    rows = replay(Path(sys.argv[1]).resolve())
    with Path(sys.argv[2]).open(encoding="utf-8-sig") as f:
        previous = {int(r["id"]): r for r in csv.DictReader(f)}
    for row in rows:
        ref = previous[row["id"]]
        require(all(row[k] == int(ref[k]) for k in ("rank", "physical_device", "cards", "step")), "Wrong rank")
        actual = int(ref["snapshot_step3_B"])
        row.update(previous_B=int(ref["automatic_B"]), snapshot_step3_B=actual,
                   error_pct=round((row["peak_B"]-actual)*100/actual, 6))
    with Path(sys.argv[3]).open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
