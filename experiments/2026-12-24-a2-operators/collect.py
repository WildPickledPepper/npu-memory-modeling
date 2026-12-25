"""Reduce private CANN debug logs to checked workspace records and a public inventory."""
import ast
import csv
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"src"))
from mempred.backend import validate_backend
from mempred.operator_workspace import key

ATTRS = {
    "relu": {}, "silu": {}, "gelu": {}, "sigmoid": {}, "rsqrt": {}, "add": {},
    "mean_last": {}, "sum_dim": {"dim": 0}, "mean_dim": {"dim": 0},
    "softmax": {"upcast_dtype": None}, "topk": {"k": 4}, "layer_norm": {},
    "matmul": {}, "bmm": {}, "conv1d": {}, "conv2d": {}, "conv3d": {},
    "embedding": {}, "grad_add": {}, "gather_last": {}, "batch_norm2d": {},
    "flash_attention": {"num_heads": 4, "layout": "BNSD", "scale": 0.125, "keep_prob": 1.0},
    "max_pool2d": {"kernel_size": 2, "padding": 0, "stride": 2},
    "adaptive_avg_pool2d": {"output_size": [1, 1]},
}
DTYPES = {"torch.bfloat16": "bf16", "torch.float32": "fp32", "torch.int64": "int64"}


def inventory():
    tree = ast.parse((ROOT/"src/mempred/ops.py").read_bytes())
    f = next(n for n in tree.body if getattr(n, "name", None) == "emit_forward")
    return {v.value for n in ast.walk(f) if isinstance(n, ast.Compare) and getattr(n.left, "id", None) == "op"
            for v in ast.walk(n) if isinstance(v, ast.Constant) and isinstance(v.value, str)}


def parse(path, rank=None):
    current = None
    inputs = {}
    done = False
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        if rank is not None and not line.startswith(f"rank{rank}.log:"):
            continue
        if "@@WS" in line:
            mark = json.loads(line.split("@@WS")[1].split("@@")[0])
            tag = mark["tag"]
            if tag == "env":
                assert mark["hardware"] == "Ascend910B4" and mark["torch_npu"] == "2.10.0.post7"
                assert mark["torch"] == "2.10.0+cpu" and mark["hf32"] is False
            elif tag == "args":
                inputs[mark["name"]] = mark["inputs"]
            elif tag == "begin":
                assert current is None
                current = dict(name=mark["name"], phase=mark["phase"], plans=[], requests=[],
                               rank=rank, inputs=inputs.get(mark["name"], []))
            elif tag == "end":
                yield dict(current, events=mark["events"])
                current = None
            elif tag == "done":
                done = True
            else:
                raise ValueError(mark)
        elif current is not None:
            query = re.search(r"OpName:\[(\w+)_\d+\] workspaceSize_:(\d+)", line)
            if query:
                current["plans"].append([query[1], int(query[2])])
            request = re.search(r"Alloc workspace (\d+) bytes", line)
            if request:
                current["requests"].append(int(request[1]))
    assert done and current is None


def export(row):
    name, phase = row["name"], row["phase"]
    op = name.split(".")[0]
    attrs = ATTRS.get(op)
    if name.startswith("conv1d."):
        attrs = {"padding": 3, "groups": 6144}
    if name.startswith("softmax."):
        attrs = {"upcast_dtype": "fp32"}
    plans = [(label, size) for label, size in row["plans"] if label != "aclnnCast"]
    if attrs is None or len(plans) != 1 or (op == "rsqrt" and phase == "backward"):
        return None
    label, size = plans[0]
    if row["requests"] != ([size] if size else []):
        return None
    events = row["events"]
    if size and not any(a[1] == size and b == [a[0], -size] for a, b in zip(events, events[1:])):
        return None
    args = [[shape, stride, DTYPES[dt], grad] for shape, stride, dt, grad in row["inputs"]]
    return key(op, phase, args, attrs), dict(bytes=size, source=f"{label} isolated {name} {phase}")


def collect(log, comm, out):
    rows = [*parse(log), *parse(comm, 0), *parse(comm, 1)]
    assert inventory() == {r["name"].split(".")[0] for r in rows} - {"grad_add", "adamw_single", "adamw_foreach"}
    profile = json.loads((ROOT/"evidence/2026-12-24-aclnn-workspace/profile.json").read_bytes())
    records = {}
    for row in rows:
        result = export(row)
        row["reusable"] = bool(result)
        if result:
            sig, value = result
            assert sig not in records or value == records[sig]
            records[sig] = value
    profile["aclnn_ops"] = dict(environment=profile["aclnn_matmul"]["environment"], records=records)
    profile["tied_grad_add"] = "out_of_place"
    validate_backend(profile)
    out.mkdir(exist_ok=True, parents=True)
    with (out/"survey.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, separators=(",", ":")) if isinstance(v, list) else v
                             for k, v in row.items()})
    (out/"profile.json").write_text(json.dumps(profile, indent=2)+"\n", encoding="utf8", newline="\n")
    print(len(rows), "windows,", len(records), "records,", len({json.loads(k)[0] for k in records}), "kinds")


if __name__ == "__main__":
    collect(sys.argv[1], sys.argv[2], Path(sys.argv[3]))
