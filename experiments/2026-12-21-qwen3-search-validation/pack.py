"""Package the measurement inputs, without the predicted numbers or the collection of source evidence."""
import argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from bench import DATA, HERE, SCRIPTS, job_for, read, sha, write
from compare import load_forecast
from forecast import EXAMPLES, build_graph
from mempred import ModelGraphSpec


def package(output):
    report = load_forecast(DATA)
    graph = ModelGraphSpec.from_dict(build_graph(read(EXAMPLES / "qwen3_32b_config.json"), 2048))
    shapes = {p.name.replace("layers.0.", "layers.{i}."): list(p.shape) for p in graph.manifest.parameters
              if "layers." not in p.name or "layers.0." in p.name}
    spec = dict(cards=report["requirements"]["world_size"], steps=report["steps"], lr=report["lr"],
                forecast_sha256=sha(DATA / "forecast.json"), trainer_sha256=sha(SCRIPTS / "train_qwen3.py"),
                bench_sha256=sha(HERE / "bench.py"), shapes=shapes,
                jobs={c["id"]: c["job_sha256"] for c in report["cases"]})
    for name in spec["jobs"]:
        job_for(spec, name)
    suite = DATA / "suite.json"
    if not suite.exists():
        write(suite, spec)
    elif read(suite) != spec:
        raise ValueError("Measurement inputs changed. Create a new campaign.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as z:
        for path in (suite, HERE / "bench.py", SCRIPTS / "train_qwen3.py", HERE / "RUN.md"):
            z.write(path, path.name)
        for name in spec["jobs"]:
            z.write(DATA / "jobs" / f"{name}.json", f"jobs/{name}.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    package(parser.parse_args().out)
