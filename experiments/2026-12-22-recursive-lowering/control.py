"""Seal a draft-only control. No access to review decisions or reference data."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter


LOCK = "23e48ed4c0fa01c6ad2cd61cf4b62fc5b5e059dc175360d53fb4a80efe21f921"


def save(path, payload):
    data = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
    with path.open("xb") as stream:
        stream.write(data)
    return sha256(data).hexdigest()


def run(root):
    data = (root / "lock.json").read_bytes()
    if sha256(data).hexdigest() != LOCK:
        raise ValueError("Unexpected snapshot")
    frozen = json.loads(data)
    for name, digest in frozen.items():
        if sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed input {name}")
    sys.path.insert(0, str(root / "src"))
    from mempred import prepare_candidate, prepare_prediction_context, predict_rank
    from mempred.framework_spec import _digest

    dest = root / "control"
    dest.mkdir()
    hashes = {}
    for group, ids in json.loads((root / "groups.json").read_bytes()).items():
        for i in ids:
            folder = root / group / str(i)
            g, p, f, o = (json.loads((folder / (k + ".json")).read_bytes())
                          for k in ("draft", "plan", "facts", "options"))
            row = dict(id=i, group=group, graph=_digest(g), plan=_digest(p), facts=_digest(f), options=_digest(o))
            start = perf_counter()
            try:
                context = prepare_prediction_context(g, p, facts=f, evidence_root=root / "input")
                point = prepare_candidate(context, o, rank=0)
                result = predict_rank(point, rank=0, quick=True)
                peak = result.steady_peak
                row.update(device=result.device_id, rank=result.rank, world=point.plan.world_size,
                           step=peak["step"], scope=result.metric_scope, peak_B=peak["peak_bytes"],
                           cold_B=result.cold_peak["peak_bytes"], trigger=peak["op"], phase=peak["phase"])
            except Exception as exc:
                row["error"] = repr(exc)
                print("Unsupported control", i, repr(exc)[:180], flush=True)
            row["seconds"] = round(perf_counter() - start, 6)
            hashes[str(i)] = save(dest / f"{i}.json", row)
        print(group, len(hashes), flush=True)
    print("Control seal", save(dest / "seal.json", hashes))


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
