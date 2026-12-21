"""Exercise inspect-source through the prediction CLI, offline, on the pre-run case index."""
import argparse
import ast
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from mempred.cli import main


def sha(data):
    return hashlib.sha256(data).hexdigest()


def inventory(data):
    # Independent syntax census. Count call sites, including nested calls and branches.
    tree = ast.parse(data)
    names = {"torch.nn.Linear", "torch.nn.Embedding"}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for item in node.names:
                if item.name == "torch.nn" and item.asname:
                    names.update(item.asname + "." + kind for kind in ("Linear", "Embedding"))
                if item.name == "torch" and item.asname:
                    names.update(item.asname + ".nn." + kind for kind in ("Linear", "Embedding"))
        if isinstance(node, ast.ImportFrom) and not node.level:
            for item in node.names:
                if node.module == "torch" and item.name == "nn":
                    names.update((item.asname or "nn") + "." + kind for kind in ("Linear", "Embedding"))
                if node.module == "torch.nn" and item.name in ("Linear", "Embedding"):
                    names.add(item.asname or item.name)
    return Counter((node.lineno, ast.unparse(node)) for node in ast.walk(tree)
                   if isinstance(node, ast.Call) and ast.unparse(node.func) in names)


def write_table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def shapes(site):
    if site["weight_shape"]:
        return [site["weight_shape"]]
    active = [v["weight_shape"] for v in site.get("variants", [])
              if v["status"] not in ("different_config", "inactive")]
    return sorted({tuple(s) for s in active}) if active and all(active) else []


def run(root, out):
    manifest = json.loads((root / "manifests/sha256_manifest.json").read_bytes())

    def read(name):
        data = (root / name).read_bytes()
        if sha(data) != manifest[name]:
            raise ValueError(f"Input hash mismatch for {name}")
        return data

    cases = json.loads(read("index/cases_144.json"))
    if sorted(c["id"] for c in cases) != list(range(1, 145)):
        raise ValueError("Expected 144 unique cases")
    out.mkdir(parents=True, exist_ok=False)
    detail = out / "reports"
    detail.mkdir()
    rows, files, unique, sites, failures = [], [], {}, [], []
    for c in cases:
        config = c["model_config_path"]
        content = read(config)
        digest = sha(content)
        if c.get("model_config_sha256") and c["model_config_sha256"] != digest:
            raise ValueError(f"Config does not match case {c['id']}")
        raw = json.loads(content)
        section = "text_config" if "text_config" in raw else None
        cfg = raw[section] if section else raw
        depth = cfg.get("num_hidden_layers", cfg.get("num_layers"))
        if c["layer_override"] and int(c["layer_override"]) != depth:
            raise ValueError(f"Layer count mismatch in {c['id']}")
        meta = dict(id=c["id"], family=c["model_family"], model=c["model_name"], layers=depth,
                    config_sha256=digest, section=section or "<root>")
        counts = Counter()
        for source in dict.fromkeys(c["model_source_paths"]):
            data = read(source)
            key = digest, sha(data), section
            temp = out / "next.json"
            args = ["inspect-source", "--model-config", str(root / config), "--model-source",
                    str(root / source), "--out", str(temp)]
            if section:
                args.extend(["--config-section", section])
            if c["train_script_path"]:
                read(c["train_script_path"])
                args.extend(["--train-script", str(root / c["train_script_path"])])
            # A plugin may use the corresponding imported config from another indexed source.
            for stmt in ast.parse(data).body:
                if not isinstance(stmt, ast.ImportFrom) or not stmt.module:
                    continue
                module = stmt.module.split(".")[-1]
                if not module.startswith("configuration_"):
                    continue
                possible = {Path(s).with_name(module + ".py").as_posix() for s in c["model_source_paths"]}
                matched = possible & manifest.keys()
                if len(matched) == 1:
                    sibling = matched.pop()
                    read(sibling)
                    if Path(sibling).parent != Path(source).parent and not stmt.level:
                        args.extend(["--config-source", str(root / sibling)])
            try:
                if main(args, include_benchmarks=False) != 0:
                    raise ValueError("CLI failed")
                result = json.loads(temp.read_bytes())["model_source"]["config_bindings"]
            except (SystemExit, ValueError, OSError, KeyError) as exc:
                failures.append(dict(id=c["id"], source=source, error=str(exc)))
                continue
            if (result["config_sha256"], result["source_sha256"], result["section"]) != key:
                raise ValueError("Report provenance mismatch")
            trace = result.get("configuration_source")
            if trace and not any(manifest.get(Path(s).with_name(trace["file"]).as_posix()) == trace["sha256"]
                                 for s in c["model_source_paths"]):
                raise ValueError("Unknown configuration source")
            candidates = result["layer_candidates"]
            census = inventory(data)
            found = Counter((s["line"], s["expression"]) for s in candidates)
            if found - census:
                raise ValueError(f"Unmatched candidate {source}: {found - census}")
            tally = dict(calls=census.total(), candidates=len(candidates),
                         resolved=sum(bool(shapes(s)) for s in candidates),
                         missed=(census - found).total(), review=len(result["review"]))
            counts.update(tally)
            if key not in unique:
                report = detail / f"{len(unique)+1:03d}.json"
                unique[key] = report
                temp.replace(report)
                info = dict(**meta, source=source, report=report.name)
                for s in candidates:
                    sites.append(dict(**info, line=s["line"], scope=s["scope"], expression=s["expression"],
                                      status="resolved" if shapes(s) else
                                      ("inactive" if s["status"] == "inactive" else "unknown"),
                                      shape=json.dumps(shapes(s)) if shapes(s) else ""))
                for line, expr in (census - found).elements():
                    sites.append(dict(**info, line=line, scope="", expression=expr, status="missed", shape=""))
            else:
                report = unique[key]
                previous = json.loads(report.read_bytes())["model_source"]["config_bindings"]
                if previous != result:
                    raise ValueError(f"Inconsistent results on repeated inputs {key}")
                temp.unlink()
            files.append(dict(**meta, source=source, source_sha256=key[1], report=report.name, **tally))
        rows.append(dict(**meta, **counts, expected_files=len(set(c["model_source_paths"]))))
    (out / "errors.json").write_text(json.dumps(failures, indent=2), encoding="utf8")
    if failures or len(files) != sum(r["expected_files"] for r in rows):
        raise ValueError(f"{len(failures)} failures, see errors.json")
    write_table(out / "files.csv", files)
    write_table(out / "cases.csv", rows)
    write_table(out / "sites.csv", sites)
    print(len(rows), "cases,", len(files), "invocations,", len(unique), "unique pairs")
    print(Counter(s["status"] for s in sites))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.root, args.out)
