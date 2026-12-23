"""Offline checks for the sealed jobs and scorer. No real device measurements."""
import json
import math
from pathlib import Path
import struct
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture
def campaign(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "experiments/2026-12-21-qwen3-search-validation"))
    import bench
    import compare
    return bench, compare, bench.read(bench.DATA / "suite.json")


def test_frozen_jobs_and_headers(campaign, tmp_path):
    bench, compare, spec = campaign
    forecast = compare.load_forecast(bench.DATA)
    assert bench.sha(bench.HERE / "bench.py") == spec["bench_sha256"]
    assert bench.sha(bench.SCRIPTS / "train_qwen3.py") == spec["trainer_sha256"]
    assert len(spec["jobs"]) == len(forecast["cases"]) == 12
    for row in forecast["cases"]:
        job = bench.job_for(spec, row["id"])
        assert row["job_sha256"] == spec["jobs"][row["id"]]
        assert len(row["rank_peaks"]) == 8 and max(row["rank_peaks"]) == row["peak_bytes"]
        assert job["checkpoint_layers"] == list(range(row["choice"]["checkpoint"]))
        assert job["loss_tile_tokens"] == row["choice"]["loss_tile_tokens"]
        assert job["cpu_offload_params"] == row["choice"]["cpu_offload_params"]
        bench.validate(job, job["model_config"], 8, 3 * 8 * 2049, 3)
    bench.write(tmp_path / "config.json", job["model_config"])
    # A tiny synthetic shard exercises the reader without allocating model weights.
    spec["shapes"] = {"w": [3, 4]}
    nbytes = math.prod(spec["shapes"]["w"]) * 2
    header = json.dumps({"w": dict(shape=[3, 4], data_offsets=[0, nbytes], dtype="BF16")}).encode()
    path = tmp_path / "model.safetensors"
    path.write_bytes(struct.pack("<Q", len(header)) + header + bytes(nbytes))
    data = bench.token_data(job, 3, None)
    assert bench.preflight(tmp_path, spec, list(spec["jobs"]), data)["shards"] == 1
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="complete BF16"):
        bench.preflight(tmp_path, spec, ["A01"], data)


def test_worker_sampling_and_incomplete_ranks(campaign, tmp_path, monkeypatch):
    bench, compare, spec = campaign
    bench.write(tmp_path / "run.json", dict(suite_sha256=bench.sha(bench.DATA / "suite.json"),
                cases=["A01", "A02"], tokens_sha256="test", config_sha256="test", index_sha256=None))
    args = SimpleNamespace(worker="A01", out=tmp_path / "A01", cann="test")
    args.out.mkdir()
    events = []
    npu = SimpleNamespace(get_device_name=lambda i: "test", synchronize=lambda i: events.append("sync"),
                          reset_peak_memory_stats=lambda i: events.append("reset"),
                          memory_allocated=lambda i: 1, memory_reserved=lambda i: 2,
                          max_memory_allocated=lambda i: 100 + i, max_memory_reserved=lambda i: 500)
    for key, module in {"torch": SimpleNamespace(npu=npu, __version__="2.10.0"),
                        "torch_npu": SimpleNamespace(__version__="test"),
                        "transformers": SimpleNamespace(__version__="4.57.1")}.items():
        monkeypatch.setitem(sys.modules, key, module)

    def fake_train(job, args, count, observe):
        assert args.save is None
        for step in range(1, args.steps + 1):
            observe("begin", step)
            observe("end", step)

    monkeypatch.setattr(bench, "train", fake_train)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    monkeypatch.setenv("WORLD_SIZE", "8")
    for rank in range(8):
        monkeypatch.setenv("RANK", str(rank))
        monkeypatch.setenv("LOCAL_RANK", str(rank))
        bench.worker(args, spec)
    assert events == ["sync", "reset", "sync"] * 24
    bench.write(args.out / "exit.json", {"returncode": 0})
    args.worker = "A02"
    args.out = tmp_path / "A02"
    args.out.mkdir()
    monkeypatch.setattr(bench, "train", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("out of memory")))
    with pytest.raises(RuntimeError):
        bench.worker(args, spec)
    score = compare.compare([tmp_path])
    assert score["successful"] == 1
    assert score["cases"]["A01"]["measured_bytes"] == 107
    assert score["cases"]["A01"]["measured_rank"] == 7
    assert score["cases"]["A02"]["status"] == "oom"
    (tmp_path / "A01/rank-7.jsonl").unlink()
    assert compare.compare([tmp_path])["successful"] == 0
