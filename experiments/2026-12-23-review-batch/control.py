"""R15 input-only control. Verify the frozen package before importing it."""
from hashlib import sha256
import json
from pathlib import Path
import sys


LOCK = "ebdecbf91a9bf5fd5b3f637dfc66669ff428f6871a5ccd3674a003457f2a250d"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def snapshot(root):
    require(sha(root/"lock.json") == LOCK, "Changed input lock")
    files = load(root/"lock.json")
    for name, digest in files.items():
        path = (root/name).resolve()
        require(path.is_relative_to(root) and sha(path) == digest, f"Changed frozen file {name}")
    for name in ("src", "skills", "input", "manifests"):
        actual = {p.relative_to(root).as_posix() for p in (root/name).rglob("*") if p.is_file()}
        require(actual == {k for k in files if k.startswith(name + "/")}, f"Unexpected files in {name}")
    groups = load(root/"groups.json")
    require(sorted(i for ids in groups.values() for i in ids) == list(range(1, 145)), "Assignment changed")
    batches = {}
    for group, ids in groups.items():
        jobs = load(root/"manifests"/f"{group}.json")["cases"]
        require([j["id"] for j in jobs] == ids, f"Invalid manifest for {group}")
        batches[group] = jobs
    sys.path.insert(0, str(root/"src"))
    return batches


def run(root):
    batches = snapshot(root)
    from mempred.review_batch import _load
    from mempred.framework_spec import _digest
    from mempred import prepare_candidate, predict_rank
    cases = load(root/"input/index/cases_144.json")
    rows = []
    for group, jobs in batches.items():
        for job in jobs:
            i = job["id"]
            case = cases[i-1]
            ctx, _, _, options = _load(root/"input", job, {})
            point = prepare_candidate(ctx, options, rank=0)
            res = predict_rank(point, rank=0, quick=True)
            pk = res.steady_peak
            require(case["id"] == i and res.rank == 0 and pk["step"] == 3
                    and case["physical_device_ids"][0] == res.device_id
                    and res.metric_scope == "logical_device_allocated_bytes"
                    and point.plan.world_size == case["world_size"], f"Wrong scope {i}")
            rows.append(dict(id=i, group=group, rank=res.rank, device=res.device_id,
                             cards=point.plan.world_size, step=pk["step"], scope=res.metric_scope,
                             inputs=_digest([ctx.fingerprint(), options]), graph=_digest(ctx.graph),
                             effective=_digest(point.graph.to_dict()), plan=_digest(point.plan.to_dict()),
                             peak_B=pk["peak_bytes"], trigger=pk["op"], phase=pk["phase"]))
        print(group, len(rows), flush=True)
    dest = root/"control.json"
    with dest.open("xb") as stream:
        stream.write(json.dumps(rows, sort_keys=True).encode())
    print("Control SHA-256", sha(dest))


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
