"""Exercise production inspect-source, comparing only after all inventories are on disk."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from mempred.cli import main
from mempred.ir import ModelGraphSpec
from mempred.framework_spec import _digest
from run import write_table


def read(path):
    return json.loads(path.read_bytes())


def compare(i, reference, expected, actual, differences):
    counts = Counter()
    for name in sorted(expected.keys() | actual.keys()):
        if name not in actual:
            fields = ["missing"]
        elif name not in expected:
            fields = ["extra"]
        else:
            fields = [k for k in ("shape", "dtype", "tied_to") if expected[name][k] != actual[name][k]]
        if fields:
            counts.update(fields)
            differences.append(dict(id=i, reference=reference, name=name, fields=",".join(fields),
                                    expected=json.dumps(expected.get(name)), generated=json.dumps(actual.get(name))))
    return counts


def run(inputs, meta, outputs, dest):
    cases = read(inputs / "index/cases_144.json")
    dest.mkdir(parents=True, exist_ok=False)
    if sorted(c["id"] for c in cases) != list(range(1, 145)):
        raise ValueError("Expected the full input set")
    for c in cases:
        i = c["id"]
        sources = [inputs / path for path in c["model_source_paths"]]
        config = inputs / c["model_config_path"]
        args = ["inspect-source", "--model-config", str(config), "--out", str(dest / f"{i}.json")]
        if c["train_script_path"]:
            args.extend(["--train-script", str(inputs / c["train_script_path"])])
        if c["model_family"] == "Qwen4":
            base, = config.parent.glob("*raw_disk*.json")
            args.extend(["--base-model-config", str(base), "--config-section", "text_config",
                         "--config-source", str(sources[2].with_name("configuration_qwen4_moe.py")),
                         "--model-source", str(sources[1])])
        else:
            args.extend(["--model-source", str(sources[0])])
            if "num_layers" in read(config) and "num_hidden_layers" not in read(config):
                for source in sources[1:]:
                    args.extend(["--module-source", str(source)])
        if main(args, include_benchmarks=False):
            raise ValueError(f"CLI failed on {i}")

    summary, differences = [], []
    for c in cases:
        i = c["id"]
        b = read(dest / f"{i}.json")["model_source"]["config_bindings"]
        inventory = b["parameter_inventory"]
        actual = inventory["parameters"]
        if not actual:
            print(i, inventory["review"])
        refs = {}
        if c["model_family"] != "Qwen4":
            work, = outputs.glob(f"skill-eval-r[78]/g*/work/{i}")
            graph = ModelGraphSpec.from_json(work / "graph.json")
            if _digest(graph.to_dict()) != read(work / "prediction/seal.json")["model_graph_sha256"]:
                raise ValueError(f"Graph changed for {i}")
            refs["manual"] = {("model.layers." + p.name[6:] if p.name.startswith("layer.") else p.name):
                              dict(shape=list(p.shape), dtype=p.dtype, tied_to=p.tied_to)
                              for p in graph.manifest.parameters}
        if any("/transformers_" in s for s in c["model_source_paths"]):
            data = read(meta / f"{i}.json")
            if (data["id"] != i or len(data["sources"]) != 2 or not all(data["sources"].values())
                    or data["config_sha256"] != b["config_sha256"]):
                raise ValueError(f"Wrong meta reference for {i}")
            raw = read(inputs / c["model_config_path"])
            if "base_config" in b:
                full = read((inputs / c["model_config_path"]).parent / b["base_config"]["file"])
                for key in ("vision_config", "text_config"):
                    full[key].update(raw[key])
                raw = full
            if data["effective_config_sha256"] != hashlib.sha256(json.dumps(raw, sort_keys=True).encode()).hexdigest():
                raise ValueError(f"Different input configurations for {i}")
            refs["meta"] = {n: x for n, x in data["parameters"].items()
                            if c["model_family"] != "Qwen4" or not n.startswith("model.visual.")}
        for ref, expected in refs.items():
            counts = compare(i, ref, expected, actual, differences)
            summary.append(dict(id=i, model=c["model_name"], reference=ref, expected=len(expected),
                                generated=len(actual), missing=counts["missing"], extra=counts["extra"],
                                shape=counts["shape"], dtype=counts["dtype"], alias=counts["tied_to"]))
    write_table(dest / "inventory.csv", summary)
    if differences:
        write_table(dest / "differences.csv", differences)
    print(len(summary), "comparisons", len(differences), "differences")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
