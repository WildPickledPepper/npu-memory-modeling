"""Verify every sealed prediction before opening any reference data."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys


def read(path, expected=None):
    data = path.read_bytes()
    if expected and hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Digest mismatch for {path}")
    return json.loads(data)


def verify(folder, inputs):
    version = (folder / "version.txt").read_text().strip()
    files_seen = {}
    manifest = read(inputs / "manifests/sha256_manifest.json")
    def check_file(name, expected):
        target = (inputs / name).resolve()
        if not target.is_relative_to(inputs.resolve()):
            raise ValueError("Input outside training bundle")
        if name not in files_seen:
            files_seen[name] = hashlib.sha256(target.read_bytes()).hexdigest()
        if expected != files_seen[name] or manifest.get(name, expected) != expected:
            raise ValueError(f"Training source changed: {name}")

    check_file("index/cases_144.json", manifest["index/cases_144.json"])
    rows = {}
    for group in range(1, 9):
        path = folder / f"g{group:02}"
        seal = read(path / "seal.json")
        if not version or seal["version"] != version:
            raise ValueError("Mixed engine versions")
        cases = read(inputs / "index/cases_144.json", seal["index"])
        for key, checksum in seal["results"].items():
            i = int(key)
            if i in rows or not 1 <= i <= 144 or key != str(i):
                raise ValueError(f"Invalid or duplicate index {key}")
            case = cases[i - 1]
            result = read(path / key / "result.json", checksum)
            if case["id"] != i or result["id"] != i or result["version"] != version:
                raise ValueError(f"ID or version mismatch on {key}")
            files = result["files"]
            for name, digest in files.items():
                if name not in ("graph.json", "inputs.json", "audit.json"):
                    raise ValueError(f"Unexpected evidence {name}")
                data = read(path / key / name, digest)
                if name == "graph.json":
                    if (data["dims"]["S"] != case["seq_len"] or data["dims"]["B"] != case["micro_batch_size"]
                            or not data["blocks"][-1]["is_loss_block"]):
                        raise ValueError(f"Graph mismatch on {i}")
                if name == "inputs.json":
                    if data["plan"]["world_size"] != case["world_size"]:
                        raise ValueError(f"World size mismatch on {i}")
                    for source, expected in data["hashes"].items():
                        check_file(source, expected)
            if result["status"] == "ok" and (
                    set(files) != {"graph.json", "inputs.json", "audit.json"}
                    or result["steps"] != 3 or result["scope"] != "logical_device_allocated_bytes"
                    or result["rank"] != 0 or result["device"] != case["physical_device_ids"][0]
                    or not 0 < result["peak"] or "error" in result):
                raise ValueError(f"Incompatible prediction {key}")
            rows[i] = dict(id=i, group=group, model=case["model_name"], framework=case["framework_entry"],
                           mode=case["mode"], cards=case["world_size"], status=result["status"],
                           graph_sha256=files.get("graph.json", ""), result_sha256=checksum,
                           ops=result.get("ops"), aggregate=result.get("aggregate"), rank=result.get("rank"),
                           physical_device=result.get("device"), step=result.get("steps"),
                           resident_B=result.get("resident"), cold_B=result.get("cold"), peak_B=result.get("peak"),
                           trigger=result.get("trigger"), snapshot_step3_B=None, error_pct=None)
    if set(rows) != set(range(1, 145)):
        raise ValueError("Incomplete sealed set")
    return rows


def compare(folder, inputs, reference, dest):
    rows = verify(folder, inputs)
    with reference.open(encoding="utf-8-sig") as f:
        refs = {int(r["id"]): r for r in csv.DictReader(f)}
    if rows.keys() != refs.keys():
        raise ValueError("Different sample sets")
    for i, row in rows.items():
        if row["status"] != "ok":
            print("Unresolved", i, row["status"])
            continue
        ref = refs[i]
        if any(int(ref[k]) != row[k] for k in ("rank", "physical_device", "cards")):
            raise ValueError(f"Incompatible reference {i}")
        actual = int(ref["snapshot_step3_B"])
        row.update(snapshot_step3_B=actual, error_pct=round(100 * (row["peak_B"] / actual - 1), 6))
    dest.mkdir(exist_ok=False, parents=True)
    with (dest / "comparison.csv").open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[1].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows[i] for i in sorted(rows))
    print("Graphs", sum(bool(r["graph_sha256"]) for r in rows.values()))
    for cards in [None, 1, 4]:
        errors = [abs(r["error_pct"]) for r in rows.values() if r["status"] == "ok"
                  and cards in (None, r["cards"])]
        if errors:
            print(cards, len(errors), mean(errors), max(errors), sum(x <= 5 for x in errors))


if __name__ == "__main__":
    compare(*map(Path, sys.argv[1:]))
