"""Reconcile overlapping output and scratch allocations in the isolated A2 logs."""
import json
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"src"))
from mempred.operator_workspace import key
from mempred.workspace_contracts import VERSION

OLD = ROOT/"evidence/2026-12-24-offline-operators"
parse = runpy.run_path(str(ROOT/"experiments/2026-12-24-a2-operators/collect.py"))["parse"]


def linear_bytes(events, requests):
    live = peak = 0
    for _, size in events:
        live += size
        peak = max(peak, live)
    if (len(events) != 3 + 2*len(requests)
            or sorted(-n for _, n in events if n < 0) != sorted(requests)):
        raise ValueError("Expected three gradient outputs and only temporary workspaces")
    return peak-live


def profile(receipts):
    data = json.loads((OLD/"profile.json").read_bytes())
    sites = json.loads((OLD/"sites.json").read_bytes())
    records = data["aclnn_ops"]["records"]
    data["workspace_model"] = VERSION
    for receipt in receipts:
        op, args, attrs = sites[receipt["site"]]
        if op != "linear" or len(args) != 3:
            raise ValueError("Expected a biased linear projection")
        size = linear_bytes(receipt["events"], receipt["requests"])
        sig = key(op, "backward", args, attrs)
        records[sig] = dict(bytes=size, source=f"A2 bias gradient replay {receipt['site']}")
    return data


if __name__ == "__main__":
    output = Path(sys.argv[2])
    sites = json.loads((OLD/"sites.json").read_bytes())
    receipts = []
    for sample in parse(sys.argv[1]):
        i = int(sample["name"].split(".")[1])
        op, args, attrs = sites[i]
        if op == "linear" and sample["phase"] == "backward" and len(args) == 3:
            assert [x[:2] for x in args] == [x[:2] for x in sample["inputs"]]
            receipts.append(dict(site=i, events=sample["events"], requests=sample["requests"]))
    for name, obj in (("bias", receipts), ("profile", profile(receipts))):
        (output/f"{name}.json").write_text(json.dumps(obj, indent=2)+"\n", encoding="utf8", newline="\n")
