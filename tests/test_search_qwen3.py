import json
from pathlib import Path
import runpy
import subprocess
import sys

import pytest

from mempred import ModelGraphSpec

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / "skills/npu-memory-modeling"
SEARCH = ROOT / "skills/npu-memory-search"
PLANNER = SEARCH / "scripts/search_qwen3.py"
LAUNCHER = SEARCH / "scripts/train_qwen3.py"


@pytest.mark.parametrize("script", [PLANNER, LAUNCHER])
def test_old_script_paths_still_accept_the_same_arguments(script, tmp_path):
    legacy = SKILL / "scripts" / script.name
    def help_text(path):
        return subprocess.check_output([sys.executable, str(path), "--help"], cwd=tmp_path)
    assert help_text(legacy) == help_text(script)


def test_qwen3_geometry():
    config = json.loads((SKILL / "examples/qwen3_32b_config.json").read_bytes())
    build = runpy.run_path(str(PLANNER))["build_graph"]
    graph = ModelGraphSpec.from_dict(build(config, 2048))
    assert graph.manifest.summary()["device_parameter_elements"] == 32_762_123_264
    assert graph.manifest.param_map()["model.layers.63.self_attn.q_proj.weight"].shape == (8192, 5120)
    assert graph.manifest.param_map()["model.layers.63.self_attn.o_proj.weight"].shape == (5120, 8192)
    with pytest.raises(ValueError):
        build(dict(config, attention_bias=True), 2048)


def test_training_export_and_preflight(tmp_path):
    config = json.loads((SKILL / "examples/qwen3_32b_config.json").read_bytes())
    config.update(hidden_size=16, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                  head_dim=4, intermediate_size=24, vocab_size=32)
    (tmp_path / "config.json").write_text(json.dumps(config))
    out = tmp_path / "jobs"
    subprocess.run([sys.executable, str(PLANNER), "--model-config", "config.json", "--cards", "2",
                    "--sequence", "160", "--allow-offload", "--out", str(out)], cwd=tmp_path, check=True)
    report = json.loads((out / "search.json").read_bytes())
    assert report["complete"] and report["evaluated"] + report["pruned"] == 32
    (tmp_path / "ids.bin").write_bytes(bytes(161 * 2 * 8))
    for name in report["recommendations"]:
        job = out / name / "train.json"
        subprocess.run([sys.executable, str(LAUNCHER), "--check-only", "--weights", ".", "--tokens", "ids.bin",
                        "--steps", "1", "--lr", "1e-5", "--job", str(job), "--save", "ckpt"],
                       cwd=tmp_path, check=True)
        invalid = dict(json.loads(job.read_bytes()), global_batch=3)
        with pytest.raises(ValueError, match="Global batch"):
            runpy.run_path(str(LAUNCHER))["validate"](invalid, config, 2, 322, 1)
