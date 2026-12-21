"""Check meta snapshots against expanded source candidates and the archived manual manifests."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

from compare_manifests import ModelGraphSpec, digest, expand, read, write
from mempred.source_inspect import inspect_modeling_source
from meta_parameters import effective_config


def qwen4_text(inputs, case, cfg, dest):
    path = dest / f"effective-{case['id']}.json"
    path.write_text(json.dumps(cfg, sort_keys=True), encoding="utf8")
    source = inputs / case["model_source_paths"][1]
    config_class = (inputs / case["model_source_paths"][2]).with_name("configuration_qwen4_moe.py")
    report = inspect_modeling_source(source, model_config=path, config_section="text_config",
                                     config_source=config_class, trainer=inputs / case["train_script_path"])
    return expand(cfg["text_config"], [report.config_bindings], source.read_text(encoding="utf-8-sig"),
                  "bf16", vision=True)


def compare(i, reference, actual, label, differences):
    counts = Counter()
    for name in sorted(reference.keys() | actual.keys()):
        left, right = reference.get(name), actual.get(name)
        if not left or not right:
            keys = ["only_meta" if right else "missing_meta"]
        else:
            keys = [k for k in ("shape", "dtype", "tied_to") if left[k] != right[k]]
        counts.update(keys)
        if keys:
            differences.append(dict(id=i, reference=label, name=name, fields=",".join(keys),
                                    expected=json.dumps(left), meta=json.dumps(right)))
    return counts


def run(inputs, manual, meta, dest, early_graph=None):
    dest.mkdir(parents=True, exist_ok=False)
    with (manual / "summary.csv").open(encoding="utf-8-sig") as f:
        sealed = {int(r["id"]): r for r in csv.DictReader(f)}
    rows, differences = [], []
    for case in read(inputs / "index/cases_144.json"):
        i = case["id"]
        if not any("/transformers_" in path for path in case["model_source_paths"]):
            continue
        cfg = effective_config(inputs, case)
        data = read(meta / f"{i}.json")
        signature = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
        if data["id"] != i or data["effective_config_sha256"] != signature or "error" in data:
            raise ValueError(f"Invalid snapshot for {i}")
        if len(data["sources"]) != 2 or not all(data["sources"].values()):
            raise ValueError(f"Model or config source mismatch for {i}")
        actual = data["parameters"]
        early_equal = ""
        if case["model_family"] == "Qwen4":
            scope = "upstream_text"
            reference = qwen4_text(inputs, case, cfg, dest)
            if early_graph and i == 54:
                graph = ModelGraphSpec.from_json(early_graph)
                prior = {p.name: dict(shape=list(p.shape), dtype=p.dtype, tied_to=p.tied_to)
                         for p in graph.manifest.parameters}
                early_equal = not compare(i, prior, actual, "early_graph_full", differences)
            actual = {n: r for n, r in actual.items() if not n.startswith("model.visual.")}
        else:
            scope = "expanded_and_manual"
            manifest = manual / "generated" / f"{i}.json"
            if sealed[i]["different"] != "0" or digest(manifest) != sealed[i]["generated_sha256"]:
                raise ValueError(f"Cannot assert agreement with sealed manual manifest for {i}")
            reference = read(manifest)
        counts = compare(i, reference, actual, scope, differences)
        rows.append(dict(id=i, model=case["model_name"], scope=scope, torch=data["torch"],
                         transformers=data["transformers"], registered=len(data["parameters"]),
                         compared=len(actual), only_meta=counts["only_meta"], missing_meta=counts["missing_meta"],
                         shape_diff=counts["shape"], dtype_diff=counts["dtype"], alias_diff=counts["tied_to"],
                         early_graph_full_equal=early_equal, control=data.get("reduced_cpu_control", {}).get("parameters", "")))
    write(dest / "meta.csv", rows)
    if differences:
        write(dest / "meta-differences.csv", differences)
    print(Counter(r["scope"] for r in rows), len(differences), "differences")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("inputs", "manual", "meta", "dest"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--early-graph", type=Path)
    run(**vars(parser.parse_args()))
