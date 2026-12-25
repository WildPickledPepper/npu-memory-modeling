"""Historical rank-by-rank regression. Use pre-run requests before joining recorded traces."""
import csv
from pathlib import Path
import sys

from check_skill import read, require, sha

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"src"))
from mempred import prepare_candidate, predict, predict_rank
from mempred.review_batch import _engine, _load
from mempred.snapshot_replay import replay_snapshot


def simulate(root):
    lock = read(root/"lock.json")
    for name, digest in lock.items():
        if name.startswith(("input/", "manifests/")):
            require(sha(root/name) == digest, "Changed pre-run evidence")
    cases = read(root/"input/index/cases_144.json")
    selected = {33, 35, 37, 38, 41, 42, 43, 89, 90, 94, 95, 96, 97, 98, 99, 124, 134, 140, 142, 144}
    out = []
    for path in sorted((root/"manifests").glob("g*.json")):
        for job in read(path)["cases"]:
            key = job["id"]
            if key not in selected:
                continue
            metadata = cases[key-1]
            require(metadata["id"] == key and metadata["ranks"] == list(range(4)), "Wrong rank order")
            job["plan"]["rank_devices"] = metadata["physical_device_ids"]
            ctx, _, _, opts = _load(root/"input", job, {})
            point = prepare_candidate(ctx, opts)
            result = predict(point)
            for r in result["ranks"]:
                rank = r["rank"]
                pk = predict_rank(point, rank=rank, quick=True, sensitivity=False).steady_peak
                require(pk["step"] == 3 and r["steady_bytes"] == pk["peak_bytes"], "Wrong prediction scope")
                out.append(dict(id=key, mode=metadata["mode"], rank=rank, physical_device=r["physical_device"],
                                stage=r["stage"], tp_rank=r["tp_rank"], dp_rank=r["dp_rank"], cp_rank=r["cp_rank"],
                                ep_rank=r["ep_rank"], step=3, peak_B=pk["peak_bytes"], trigger=pk["op"],
                                engine_sha256=_engine()))
            print("Simulated", key, flush=True)
    require(len(out) == len(selected)*4, "Incomplete simulation")
    return cases, out


def compare(root, cases, rows):
    with (root/"evidence/2026-12-16-sampling/captures.csv").open(encoding="utf-8-sig") as stream:
        refs = {(r["batch"], r["case"], int(r["rank"])): r for r in csv.DictReader(stream)}
    for row in rows:
        case = cases[row["id"]-1]
        ref = refs[case["batch"], case["case"], row["rank"]]
        require(int(ref["window"]) == row["step"] and int(ref["physical_device"]) == row["physical_device"],
                "Wrong measurement window or physical card")
        replay = replay_snapshot(root/"outputs/sampling"/ref["sampling_relative_path"], int(ref["trace_device"]))
        require(replay["sha256"] == ref["sha256"], "Wrong snapshot")
        actual = replay["peak_allocated_bytes"]
        row.update(snapshot_B=actual, error_pct=round(100*(row["peak_B"]/actual-1), 6))


if __name__ == "__main__":
    repo = Path(__file__).resolve().parents[2]
    cases, rows = simulate((repo/"outputs/r15").resolve())
    compare(repo, cases, rows)
    with Path(sys.argv[1]).open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r["id"], r["rank"])))
