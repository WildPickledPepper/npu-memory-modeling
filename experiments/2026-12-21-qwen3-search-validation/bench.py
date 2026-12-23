"""Single-host Ascend validation runner. No prediction results are used on the training host."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
if (HERE / "train_qwen3.py").is_file():
    SCRIPTS = DATA = HERE
else:
    SCRIPTS = HERE.parents[1] / "skills/npu-memory-search/scripts"
    DATA = HERE.parents[1] / "evidence" / HERE.name
sys.path.insert(0, str(SCRIPTS))
from train_qwen3 import train, validate


def sha(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def job_for(spec, name):
    if name not in spec["jobs"]:
        raise ValueError(f"Unknown case {name}")
    path = DATA / "jobs" / f"{name}.json"
    if sha(path) != spec["jobs"][name]:
        raise ValueError(f"Modified job {name}")
    return read(path)


def token_bytes(job, steps):
    return 8 * steps * job["global_batch"] * (job["sequence"] + 1)


def token_data(job, steps, tokens):
    size = token_bytes(job, steps)
    if tokens:
        with tokens.open("rb") as f:
            data = f.read(size)
        if len(data) != size or any(not 0 <= x < job["model_config"]["vocab_size"]
                                   for x, in struct.iter_unpack("<q", data)):
            raise ValueError("Expected enough little-endian int64 tokens in the model vocabulary")
        return data
    rng = random.Random(20261221)
    return b"".join(struct.pack("<q", rng.randrange(job["model_config"]["vocab_size"]))
                    for _ in range(size // 8))


def preflight(weights, spec, cases, data):
    cfg = read(weights / "config.json")
    for name in cases:
        job = job_for(spec, name)
        validate(job, cfg, spec["cards"], len(data) // 8, spec["steps"])
    index = weights / "model.safetensors.index.json"
    mapping = read(index)["weight_map"] if index.exists() else {}
    files = set(mapping.values()) if index.exists() else {"model.safetensors"}
    if not files:
        raise ValueError("No weight shards in index")
    expected = {}
    for name, shape in spec["shapes"].items():
        for i in range(cfg["num_hidden_layers"] if "{i}" in name else 1):
            expected[name.format(i=i)] = shape
    for f in sorted(files):
        path = (weights / f).resolve()
        if not path.is_relative_to(weights.resolve()) or not path.is_file() or not path.stat().st_size:
            raise ValueError("Missing, empty or external weight shard")
        with path.open("rb") as fp:
            n = int.from_bytes(fp.read(8), "little")
            if not 0 < n <= 100_000_000:
                raise ValueError("Invalid safetensors header size")
            header = json.loads(fp.read(n))
        payload = path.stat().st_size - 8 - n
        for key, desc in header.items():
            if key == "__metadata__":
                continue
            shape = expected.pop(key, None)
            if shape is None or shape != desc["shape"] or (mapping and mapping.get(key) != f):
                raise ValueError(f"Unexpected tensor, shape or shard for {key}")
            start, end = desc["data_offsets"]
            if (desc["dtype"] != "BF16" or not 0 <= start < end <= payload
                    or end - start != math.prod(shape) * 2):
                raise ValueError(f"Expected a complete BF16 tensor for {key}")
    if expected:
        raise ValueError(f"Missing weight tensor {next(iter(expected))}")
    return dict(config_sha256=sha(weights / "config.json"), index_sha256=sha(index) if index.exists() else None,
                tokens_sha256=hashlib.sha256(data).hexdigest(), shards=len(files))


def worker(args, spec):
    import torch
    import torch_npu
    import transformers
    rank = int(os.environ["RANK"])
    local = int(os.environ["LOCAL_RANK"])
    if (rank != local or int(os.environ["WORLD_SIZE"]) != spec["cards"]
            or int(os.environ["LOCAL_WORLD_SIZE"]) != spec["cards"]):
        raise ValueError("Expected one host with one rank per device")
    if not torch.__version__.startswith("2.10.") or transformers.__version__ != "4.57.1":
        raise ValueError("This campaign targets torch 2.10.x and transformers 4.57.1")
    name = args.worker
    job = job_for(spec, name)
    args.steps, args.lr, args.save = spec["steps"], spec["lr"], None
    path = args.out / f"rank-{rank}.jsonl"
    npu = torch.npu
    meta = dict(id=name, job_sha256=spec["jobs"][name], rank=rank, local_rank=local,
                device_index=local, torch=str(torch.__version__), torch_npu=str(torch_npu.__version__),
                transformers=transformers.__version__, cann=args.cann or os.getenv("CANN_VERSION", "unknown"))
    phase, step = "setup", 0

    def record(**item):
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({**meta, **item}) + "\n")

    def observe(event, number):
        nonlocal phase, step
        phase, step = event, number
        npu.synchronize(local)
        if event == "begin":
            if number == 1:
                meta["device_name"] = npu.get_device_name(local)
                record(status="ready", allocated_bytes=npu.memory_allocated(local))
            npu.reset_peak_memory_stats(local)
        else:
            record(status="sample", step=number, peak_allocated_bytes=npu.max_memory_allocated(local),
                   peak_reserved_bytes=npu.max_memory_reserved(local),
                   end_allocated_bytes=npu.memory_allocated(local), end_reserved_bytes=npu.memory_reserved(local))

    try:
        train(job, args, token_bytes(job, args.steps) // 8, observe=observe)
        record(status="complete")
    except Exception as exc:
        oom = "out of memory" in str(exc).lower() or type(exc).__name__ == "OutOfMemoryError"
        record(status="oom" if oom else "failed", phase=phase, step=step, error_type=type(exc).__name__)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, help="Optional int64 file. Default uses deterministic synthetic IDs.")
    parser.add_argument("--cases", nargs="+", default=["A01", "A02"])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cann", help="Installed CANN version if not in CANN_VERSION")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    spec = read(DATA / "suite.json")
    if sha(SCRIPTS / "train_qwen3.py") != spec["trainer_sha256"] or sha(Path(__file__)) != spec["bench_sha256"]:
        raise ValueError("Runner changed since packaging")
    if args.worker:
        worker(args, spec)
        return 0
    if len(set(args.cases)) != len(args.cases):
        parser.error("Use a fresh output directory for repeats")
    data = token_data(job_for(spec, args.cases[0]), spec["steps"], args.tokens)
    info = preflight(args.weights, spec, args.cases, data)
    if args.check_only:
        print("Job, config, BF16 tensor headers and token checks passed. No runtime or weight data loaded.")
        return 0
    if not args.out:
        parser.error("--out must be a new directory")
    args.out.mkdir(parents=True, exist_ok=False)
    tokens = args.out / "input.private.bin"
    tokens.write_bytes(data)
    write(args.out / "run.json", dict(info, suite_sha256=sha(DATA / "suite.json"), cases=args.cases))
    try:
        for name in args.cases:
            folder = args.out / name
            folder.mkdir()
            cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                   f"--nproc-per-node={spec['cards']}", str(Path(__file__).resolve()),
                   "--worker", name, "--weights", str(args.weights), "--tokens", str(tokens), "--out", str(folder)]
            if args.cann:
                cmd.extend(["--cann", args.cann])
            print(f"Starting {name}", flush=True)
            status = subprocess.run(cmd).returncode
            write(folder / "exit.json", {"returncode": status})
            if status:
                print(f"{name} failed. Stopped before the next case.", file=sys.stderr)
                return 1
    finally:
        tokens.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
