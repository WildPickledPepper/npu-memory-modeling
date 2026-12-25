import csv
import json
from pathlib import Path
import runpy

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks/history"
BENCH = runpy.run_path(str(ROOT / "benchmarks/score_history.py"))


def records(name):
    with (ROOT / "evidence" / name).open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def test_config_only_and_one_measurement_per_target():
    configs = (DATA / "inputs.jsonl").read_text(encoding="utf8").splitlines()
    seen, keys = set(), set()
    for line in configs:
        case = json.loads(line)
        assert case.keys() == {"case_id", "model", "training", "framework", "mode", "environment", "targets"}
        assert not any(field in line.lower() for field in (
            "peak_bytes", "graph", "agent_review", "measured", "prediction", "workspace_bytes", "_path"))
        cid = case["case_id"]
        assert cid not in seen
        seen.add(cid)
        train = case["training"]
        assert case["model"]["name"] and train["micro_batch_size"] > 0 and train["seq_len"] > 0
        assert case["targets"] and len({t["rank"] for t in case["targets"]}) == len(case["targets"])
        for t in case["targets"]:
            assert 0 <= t["rank"] < train["world_size"] and t["step"] == 3
            keys.add((cid, t["rank"], t["physical_device"], t["step"], t["metric"]))
    assert len(seen) == 161 and len(keys) == 494
    assert keys == BENCH["read_peaks"](DATA / "peaks.csv").keys()


def test_published_measurements_match_original_records():
    peaks = BENCH["read_peaks"](DATA / "peaks.csv")
    for row in records("2026-12-23-review-batch/comparison.csv"):
        key = (f"R15-{int(row['id']):03}", 0, int(row["physical_device"]), 3, "snapshot_allocated")
        assert peaks[key] == int(row["snapshot_step3_B"])
    for row in records("2026-12-24-six-card/parallel.csv"):
        key = (f"R15-{int(row['id']):03}", int(row["rank"]), int(row["physical_device"]), 3, "snapshot_allocated")
        assert peaks[key] == int(row["snapshot_B"])
    six = {}
    for folder in ("", "extended/", "deepseek/"):
        for row in records("2026-12-24-six-card/" + folder + "steps.csv"):
            if row["step"] == "3":
                key = ("SIX-" + row["case"], int(row["rank"]), int(row["physical_device"]), 3, "max_memory_allocated")
                six[key] = int(row["peak_B"])
    assert len(six) == 102 and six == {k: v for k, v in peaks.items() if k[-1] == "max_memory_allocated"}


def test_score_separates_metrics_and_rejects_wrong_keys(tmp_path):
    a = ("A", 0, 4, 3, "snapshot_allocated")
    b = ("B", 0, 5, 3, "max_memory_allocated")
    score = BENCH["score"]
    results = score({a: 3 * 2**20}, {a: 4 * 2**20, b: 10})
    assert results[a[-1]]["mae_MiB"] == 1 and results[a[-1]]["mape_pct"] == 25
    assert results[b[-1]]["missing"] == ["B/0"] and "mae_MiB" not in results[b[-1]]
    with pytest.raises(ValueError, match="Unknown"):
        score({("A", 0, 5, 3, a[-1]): 2}, {a: 2})
    path = tmp_path / "dup.csv"
    path.write_text(",".join(BENCH["FIELDS"]) + "\n" + "A,0,4,3,snapshot_allocated,100\n" * 2)
    with pytest.raises(ValueError, match="Duplicate"):
        BENCH["read_peaks"](path)
