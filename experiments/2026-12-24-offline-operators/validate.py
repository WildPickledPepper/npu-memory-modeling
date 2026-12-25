"""Reduce logs to aggregate call-local workspace sizes, with a separate shape holdout."""
import csv
import json
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"src"))
from mempred.workspace_model import VERSION, estimate
from mempred.operator_workspace import key

parse = runpy.run_path(str(ROOT/"experiments/2026-12-24-a2-operators/collect.py"))["parse"]


def prediction(name, phase):
    op, m, h, *tail = name.split(".")
    m, h = int(m), int(h)
    if op.startswith("adamw_"):
        return {"foreach": 512, "fused": 16777728, "single": 0}[op.split("_")[1]]
    if op.startswith("grouped_"):
        op = "grouped_matmul"
    if op in ("custom_op", "chunk_delta", "chunked_cross_entropy"):
        op = {"custom_op": "npu_swiglu", "chunk_delta": "chunk_delta_pair",
              "chunked_cross_entropy": "chunked_ce_reference"}[op]
    if op.startswith("router") or op.startswith("topk"):
        k = int(op[-1]) if op[-1].isdigit() else 4
        return estimate("topk", phase, m, 128 if op.startswith("router") else h, k=k)
    if op == "softmax_fp32":
        op = "softmax"
    if op in ("adaptive_avg_pool2d", "batch_norm2d", "max_pool2d"):
        m, h = max(8, m//8)**2, 32
    return estimate(op, phase, m, h, vocab=int(tail[0]) if tail else None,
                    k={"gather_last": 4, "gather_rows": 2}.get(op))


def reduce(log, group):
    for r in parse(log):
        # A workspace must also have appeared in the allocator history.
        pairs = list(r["events"])
        for n in r["requests"]:
            for j, (addr, size) in enumerate(pairs):
                if size == n and [addr, -size] in pairs[j+1:]:
                    pairs.pop(pairs.index([addr, -size], j+1))
                    pairs.pop(j)
                    break
            else:
                raise ValueError(f"unmatched workspace in {r['name']}")
        observed = max(r["requests"], default=0)
        predicted = prediction(r["name"], r["phase"])
        yield dict(split=group, sample=r["name"], phase=r["phase"],
                   status="request" if observed else "zero_query" if r["plans"] else "no_request",
                   max_request_B=observed, estimated_B=predicted,
                   error_B=None if predicted is None else predicted-observed)


def profile(out):
    a = json.loads((ROOT/"evidence/2026-12-24-a2-operators/profile.json").read_bytes())
    a["workspace_model"] = VERSION
    queries = a["aclnn_matmul"]["queries"]
    for query, size in zip((out/"linear.txt").read_text().splitlines(),
                           (out/"linear_bytes.txt").read_text().splitlines(), strict=True):
        if query in queries and queries[query] != int(size):
            raise ValueError("Planning metadata changed")
        queries[query] = int(size)
    for row in json.loads((out/"products.json").read_bytes()):
        a["aclnn_ops"]["records"][row["key"]] = dict(bytes=row["bytes"], source="A2 isolated batched product")
    sites = json.loads((out/"sites.json").read_bytes())
    for i, phase, size in json.loads((out/"variant-bytes.json").read_bytes()):
        if size is None:
            continue
        op, args, attrs = sites[i]
        signature = key(op, phase, args, attrs)
        old = a["aclnn_ops"]["records"].get(signature)
        if old and old["bytes"] != size:
            raise ValueError(f"Conflicting isolated workspace {i}")
        a["aclnn_ops"]["records"][signature] = dict(bytes=size, source=f"A2 isolated variant {i}")
    return a


def products(log, specs):
    for r in parse(log):
        i = int(r["name"].split(".")[1])
        x, sx, y, sy, transpose, dtype = specs[i]
        args = [[x, sx, dtype, True], [y, sy, dtype, True]]
        assert r["inputs"] == [[shape, stride, "torch.bfloat16", True] for shape, stride, _, _ in args]
        live = peak = 0
        for _, size in r["events"]:
            live += size
            peak = max(peak, live)
        # All outputs are still owned by the caller. Scratch may precede dB.
        assert sorted(-n for _, n in r["events"] if n < 0) == sorted(r["requests"])
        assert len(r["events"]) == (1 if r["phase"] == "forward" else 2) + 2*len(r["requests"])
        signature = key("matmul", r["phase"], args, {"transpose_b": True} if transpose else {})
        yield dict(key=signature, bytes=peak-live, events=r["events"], workspace_requests=r["requests"])


def variants(log, sites):
    for r in parse(log):
        i = int(r["name"].split(".")[1])
        op, args, _ = sites[i]
        sizes = r["requests"]
        events = r["events"]
        assert [t[:2] for t in r["inputs"]] == [t[:2] for t in args]
        # Keep a single matched, temporary workspace. Never combine a series of
        # requests, infer a zero on a cache hit, or cover an unrelated copy.
        size = None
        if len(sizes) == 1 and any(n == sizes[0] and b == [addr, -n]
                                   for (addr, n), b in zip(events, events[1:])):
            size = sizes[0]
        elif not sizes and r["plans"] and all(n == 0 for _, n in r["plans"]):
            size = 0
        if (op in ("rmsnorm", "divide_sum") or op == "linear" and r["phase"] == "backward"
                or op == "mul" and r["phase"] == "backward" and len(events) > 2):
            size = None
        yield [i, r["phase"], size]


if __name__ == "__main__":
    out = Path(sys.argv[1])
    rows = [*reduce(sys.argv[2], "development"), *reduce(sys.argv[3], "development"),
            *reduce(sys.argv[4], "review"), *reduce(sys.argv[6], "holdout")]
    for split in ("development", "review", "holdout"):
        selected = [r for r in rows if r["split"] == split]
        errors = [r["error_B"] for r in selected if r["error_B"] is not None]
        print(split, len(selected), len(errors), errors.count(0), max(map(abs, errors)))
    with (out/"operators.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if len(sys.argv) > 5:
        data = list(products(sys.argv[5], json.loads((out/"products-input.json").read_bytes())))
        (out/"products.json").write_text(json.dumps(data, separators=(",", ":"))+"\n", newline="\n")
    if len(sys.argv) > 7:
        data = list(variants(sys.argv[7], json.loads((out/"sites.json").read_bytes())))
        (out/"variant-bytes.json").write_text(json.dumps(data, separators=(",", ":"))+"\n", newline="\n")
    (out/"profile.json").write_text(json.dumps(profile(out), indent=2)+"\n", encoding="utf8", newline="\n")
