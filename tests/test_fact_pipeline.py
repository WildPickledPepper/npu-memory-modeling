"""Adversarial tests for automatic extraction, review boundaries and sensitivity."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from mempred.engine import _simulate
from mempred import (
    FrameworkSpec, TrainingPlan, analyze_uncertainty, apply_facts, extract_facts,
    graph_from_source, inspect_training_script, run_prediction, verify_facts, write_prediction_bundle,
)
from mempred.cli import main

EX = Path(__file__).resolve().parents[1] / "skills/npu-memory-modeling/examples"


def test_no_guessed_zero_grad_and_resolved_defaults(tmp_path):
    trainer = tmp_path / "train.py"
    trainer.write_text("opt.zero_grad()\n", encoding="utf-8")
    assert "zero_grad(set_to_none=unknown)" in inspect_training_script(trainer).detected_flags
    assert extract_facts(tmp_path, trainer="train.py")["review"]
    (tmp_path / "lib.py").write_text(
        "raise RuntimeError('must not execute')\nclass Optimizer:\n"
        "    def zero_grad(self, set_to_none=True): pass\n", encoding="utf-8")
    args = dict(trainer="train.py", sources=["lib.py"], zero_grad_owner="Optimizer")
    report = extract_facts(tmp_path, **args)
    assert report["locked"]["zero_grad_set_to_none"]["value"] is True
    trainer.write_text("opt.zero_grad(set_to_none=False)\n", encoding="utf-8")
    assert not extract_facts(tmp_path, **args)["locked"]["zero_grad_set_to_none"]["value"]
    with pytest.raises(ValueError, match="changed"):
        verify_facts(report, tmp_path)
    trainer.write_text("opt.zero_grad(**options)\n", encoding="utf-8")
    assert extract_facts(tmp_path, **args)["review"]


def test_config_branch_and_source_conflicts(tmp_path):
    (tmp_path / "cfg.json").write_text('{"tp_size":2,"gradient_accumulation_steps":3}', encoding="utf-8")
    (tmp_path / "train.py").write_text(
        "def train(cfg):\n    sync = cfg.tp_size == 2\n    if sync:\n"
        "        opt.zero_grad(True)\n    else:\n        opt.zero_grad(False)\n"
        "    if mystery():\n        fully_shard(m, reshard_after_forward=False)\n", encoding="utf-8")
    report = extract_facts(tmp_path, config="cfg.json", trainer="train.py", entry="train")
    assert apply_facts({}, report) == {"tp_size": 2, "grad_accum_steps": 3, "zero_grad_set_to_none": True}
    assert report["review"] and "reshard_after_forward" not in report["locked"]
    with pytest.raises(ValueError, match="Locked fact conflict"):
        apply_facts({"tp_size": 4}, report)
    report["locked"]["tp_size"]["value"] = 4
    with pytest.raises(ValueError, match="changed"):
        verify_facts(report, tmp_path)


def test_zero_precision_requires_both_config_and_source(tmp_path):
    cfg = {"bf16": {"enabled": True}, "zero_optimization": {"stage": 3}, "optimizer": {"type": "AdamW"}}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    source = tmp_path / "runtime.py"
    source.write_text(
        "class DeepSpeedBF16Config:\n    bf16_master_weights_and_grads: bool = False\n"
        "    bf16_optimizer_states: bool = False\n"
        "def _configure_master_weights(self):\n"
        "    if self.fp16_master_weights_and_gradients:\n        return torch.float16\n"
        "    elif self.bf16_master_weights_and_gradients:\n        return torch.bfloat16\n"
        "    else:\n        return torch.float32\n", encoding="utf-8")
    assert extract_facts(tmp_path, config=path.name)["review"]
    facts = extract_facts(tmp_path, config=path.name, sources=[source.name])
    assert apply_facts({}, facts) == {"sharding_strategy": "zero3", "master_dtype": "fp32", "moment_dtype": "fp32"}
    for field, value in (("master_dtype", "none"), ("moment_dtype", "bf16")):
        with pytest.raises(ValueError, match=field):
            apply_facts({field: value}, facts)
    cfg["bf16"]["bf16_master_weights_and_grads"] = True
    path.write_text(json.dumps(cfg), encoding="utf-8")
    changed = extract_facts(tmp_path, config=path.name, sources=[source.name])
    assert changed["review"] and "master_dtype" not in changed["locked"]


def test_mesh_not_selected_by_version_string(tmp_path):
    (tmp_path / "topology.json").write_text('{"data_parallel_size":1}', encoding="utf-8")
    for expr, expected in [("False", False), ("self.data_parallel_size == 1", True)]:
        (tmp_path / "mesh.py").write_text(
            f"VERSION='0.1.0'\nself.add_sub_device_mesh(('dp','fsdp'), 'dp_fsdp', flatten={expr})\n",
            encoding="utf-8")
        report = extract_facts(tmp_path, sources=["mesh.py"], config="topology.json")
        assert report["derived"]["dp_fsdp.flatten"]["value"] is expected
        assert report["review"]  # mesh shape by itself does not prove when storage is released


@pytest.fixture
def model(tmp_path):
    src = tmp_path / "model.py"
    src.write_text(
        "import torch.nn as nn\nimport torch.nn.functional as F\n"
        "raise RuntimeError('never import me')\n"
        "class Net(nn.Module):\n    def __init__(self, cfg):\n        super().__init__()\n"
        "        h = cfg.width * 2\n        self.emb = nn.Embedding(cfg.vocab, h)\n"
        "        self.layers = nn.ModuleList([nn.Linear(h,h,bias=False) for _ in range(cfg.depth)])\n"
        "    def forward(self, ids):\n        x = self.emb(ids)\n        for layer in self.layers:\n"
        "            x = x + F.silu(layer(x))\n        return x.square().mean()\n", encoding="utf-8")
    sig = {"class_name": "Net", "config": {"width": 8, "vocab": 32, "depth": 2}, "weight_dtype": "bf16",
           "inputs": {"ids": {"shape": [1, 4], "dtype": "int64"}}}
    return src, sig


def test_graph_from_model_source(model):
    source, sig = model
    graph = graph_from_source(source, sig)
    assert graph.manifest.summary()["device_parameter_elements"] == 1024
    assert [n.op for n in graph.blocks[0].ops] == ["embedding", "linear", "silu", "add",
                                                  "linear", "silu", "add", "square_mean_loss"]
    result = _simulate(graph, TrainingPlan(framework_profile="pytorch_2.x_single", sharding_strategy="none"))
    assert result.event_table[-1]["after_bytes"] == result.static_ledger.resident_steady_bytes
    source.write_text(source.read_text().replace("F.silu", "unknown_kernel"), encoding="utf-8")
    with pytest.raises(ValueError, match="needs review"):
        graph_from_source(source, sig)


@pytest.mark.parametrize("fault", ["line", "note", "release", "version"])
def test_review_rejects_silent_edits(fault):
    spec = FrameworkSpec.from_json(EX / "demo_framework.json")
    plan = TrainingPlan.from_json(EX / "demo_plan.json")
    e = spec.data["evidence"]["pre_backward"]
    if fault == "line":
        e["lines"] = [1, 1]
    elif fault == "note":
        e["note"] = "No gathers."
    elif fault == "release":
        rules = spec.data["rules"]
        rules["post_backward"].insert(0, rules["pre_backward"].pop(3))
    else:
        spec.data["version"] = "9.9.9"
    with pytest.raises(ValueError):
        spec.audit(plan, allow_assumptions=True)
    if fault != "note":
        with pytest.raises(ValueError):
            spec.bind_review(plan)


def test_sensitivity_does_not_edit_baseline(model):
    graph = graph_from_source(*model)
    plan = TrainingPlan.from_json(EX / "demo_plan.json")
    spec = FrameworkSpec.from_json(EX / "demo_framework.json")
    original = deepcopy(spec.data)
    rules = deepcopy(original["rules"])
    rules["post_backward"].insert(0, rules["pre_backward"].pop(3))
    result = analyze_uncertainty(graph, plan, [
        {"name": "control", "plan": {"moment_dtype": "bf16"}},
        {"name": "late", "rules": rules},
    ], framework_spec=spec)
    assert result["mode"] == "sensitivity_only"
    assert result["alternatives"][0]["name"] == "late"
    assert result["alternatives"][0]["delta_bytes"] > 0
    assert spec.data == original
    with pytest.raises(ValueError, match="same rank"):
        analyze_uncertainty(graph, plan, [{"name": "swap", "plan": {"rank": 1}}], framework_spec=spec)


def test_automatic_scan_skips_locks_and_rejects_overrides(tmp_path, model):
    graph = graph_from_source(*model)
    plan = TrainingPlan(framework_profile="pytorch_2.10_fsdp2", world_size=4, fsdp_size=4)
    (tmp_path / "config.json").write_text('{"moment_dtype":"bf16"}', encoding="utf-8")
    facts = extract_facts(tmp_path, config="config.json")
    options = dict(facts=facts, evidence_root=tmp_path)
    result = analyze_uncertainty(graph, plan, **options)
    keys = {key for row in result["alternatives"] for key in row["plan_changes"]}
    assert "master_dtype" in keys and "moment_dtype" not in keys
    with pytest.raises(ValueError, match="moment_dtype"):
        analyze_uncertainty(graph, plan, [{"name": "bad", "plan": {"moment_dtype": "fp32"}}], **options)


def test_review_questions_require_a_bound_resolution(tmp_path, model):
    graph = graph_from_source(*model)
    plan = TrainingPlan.from_json(EX / "demo_plan.json")
    spec = FrameworkSpec.from_json(EX / "demo_framework.json")
    (tmp_path / "train.py").write_text("opt.zero_grad()", encoding="utf-8")
    (tmp_path / "demo_plan.json").write_bytes((EX / "demo_plan.json").read_bytes())
    facts = extract_facts(tmp_path, trainer="train.py", config="demo_plan.json")
    opts = dict(facts=facts, evidence_root=tmp_path)
    with pytest.raises(ValueError, match="Unresolved facts"):
        _simulate(graph, plan, framework_spec=spec, **opts)
    spec.data["evidence"]["optimizer"]["resolves"] = list(facts["questions"])
    with pytest.raises(ValueError, match="stale"):
        _simulate(graph, plan, framework_spec=spec, **opts)
    reviewed = spec.bind_review(plan)
    result = _simulate(graph, plan, framework_spec=reviewed, **opts)
    assert not result.framework_profile["audit"]["pending_questions"]


def test_end_to_end_strict_cli(tmp_path, model):
    src, sig = model
    signature = tmp_path / "sig.json"
    signature.write_text(json.dumps(sig), encoding="utf-8")
    graph = tmp_path / "graph.json"
    assert main(["extract-graph", "--model-source", str(src), "--signature", str(signature), "--out", str(graph)]) == 0
    plan = EX / "demo_plan.json"
    facts = tmp_path / "facts.json"
    assert main(["extract-facts", "--config", "demo_train_args.json", "--evidence-root", str(EX),
                 "--source", "demo_trainer.py", "--out", str(facts)]) == 0
    cmd = ["predict", "--require-evidence", "--plan", str(plan), "--framework-spec", str(EX / "demo_framework.json"),
           "--model-graph", str(graph), "--out", str(tmp_path / "bundle")]
    with pytest.raises(SystemExit):
        main(cmd)
    unrelated = tmp_path / "missing-source.json"
    assert main(["extract-facts", "--config", "demo_train_args.json", "--evidence-root", str(EX),
                 "--out", str(unrelated)]) == 0
    with pytest.raises(SystemExit):
        main([*cmd, "--facts", str(unrelated), "--evidence-root", str(EX)])
    assert not (tmp_path / "bundle/seal.json").exists()
    assert main([*cmd, "--facts", str(facts), "--evidence-root", str(EX)]) == 0
    report = json.loads((tmp_path / "bundle/prediction_summary.json").read_text(encoding="utf-8"))
    assert report["framework_profile"]["facts"]["locked"]["master_dtype"]["value"] == "none"


def test_bare_preset_cannot_return_or_seal_a_prediction(tmp_path, model):
    graph = graph_from_source(*model)
    plan = TrainingPlan(framework_profile="pytorch_2.x_single", sharding_strategy="none")
    for options in ({}, {"require_evidence": False}, {"allow_assumptions": True}):
        with pytest.raises(ValueError, match="FrameworkSpec|source-lookup"):
            run_prediction(graph, plan, **options)
    with pytest.raises(ValueError, match="Diagnostic"):
        write_prediction_bundle(_simulate(graph, plan), tmp_path / "out")
    with pytest.raises(SystemExit):
        main(["predict", "--plan", str(EX / "sample_plan.json"), "--model-graph",
              str(EX / "qwen25_0.5b_graph.json"), "--out", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()


def test_estimate_needs_distinct_lookup_and_unchanged_sources(tmp_path, model, monkeypatch):
    from io import BytesIO
    from urllib.error import URLError
    from mempred import source_lookup

    class FakeClient:
        def open(self, url, timeout):
            if "kernel" in url:
                raise URLError("not reachable")
            return BytesIO(b"raise RuntimeError('never execute downloaded code')\n")

    monkeypatch.setattr(source_lookup, "build_opener", lambda *args: FakeClient())
    for side, url, code in [
        ("framework", "https://raw.gitcode.com/org/wrapper/raw/v1/lib.py", 0),
        ("backend", "https://raw.githubusercontent.com/org/runtime/v2/kernel.py", 1),
    ]:
        assert main(["fetch-source", "--side", side, "--url", url, "--out", str(tmp_path / side)]) == code
    assert not (tmp_path / "backend/source.py").exists()
    graph = graph_from_source(*model)
    plan = TrainingPlan(framework_profile="pytorch_2.x_single", sharding_strategy="none")
    (tmp_path / "train.json").write_text('{"world_size":1}', encoding="utf-8")
    facts = extract_facts(tmp_path, config="train.json", sources=["model.py", "framework/source.py"])
    opts = dict(facts=facts, evidence_root=tmp_path, allow_assumptions=True)
    lookup = {
        "model": dict(target="Net", version="local", impact="manual graph", file="model.py"),
        "framework": dict(target="wrapper", version="v1", impact="schedule", receipt="framework/lookup.json"),
        "backend": dict(target="kernel", version="v2", impact="workspace", receipt="backend/lookup.json"),
    }
    with pytest.raises(ValueError, match="separately"):
        run_prediction(graph, plan, source_lookup={"model": lookup["model"]}, **opts)
    for patch in ({"receipt": "backend/lookup.json"}, {"restriction": "not_supplied"}):
        bad = deepcopy(lookup)
        del bad["framework"]["receipt"]
        bad["framework"].update(patch)
        with pytest.raises(ValueError, match="wrong lookup side|not a restriction"):
            run_prediction(graph, plan, source_lookup=bad, **opts)
    with pytest.raises(ValueError, match="cannot override"):
        run_prediction(graph, plan, source_lookup=lookup, require_evidence=True, **opts)
    result = run_prediction(graph, plan, source_lookup=lookup, **opts)
    assert result.framework_profile["audit"]["mode"] == "scenario"
    assert not result.framework_profile["audit"]["strict"]
    report = result.framework_profile["source_lookup"]
    assert report["backend"]["status"] == "fetch_failed"
    assert report["framework"]["status"] == "indexed_unverified"
    assert report["training"] == {"train.json": facts["files"]["train.json"]}
    paths = write_prediction_bundle(result, tmp_path / "bundle")
    assert json.loads(Path(paths["seal_json"]).read_bytes())["purpose"] == "estimate"
    (tmp_path / "framework/source.py").write_text("pass\n", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        run_prediction(graph, plan, source_lookup=lookup, **opts)


@pytest.mark.parametrize("url", [
    "https://raw.gitcode.com/org/repo/raw/main/file.py",
    "https://raw.githubusercontent.com/org/repo/master/file.py",
    "http://raw.githubusercontent.com/org/repo/v1/file.py",
    "https://raw.githubusercontent.com@localhost/org/repo/v1/file.py",
    "https://raw.githubusercontent.com/org/repo/v1/file.py?token=bad",
])
def test_fetch_rejects_unsafe_or_unversioned_urls(tmp_path, url):
    from mempred.source_lookup import fetch_source
    with pytest.raises(ValueError):
        fetch_source("framework", url, tmp_path / "fetch")
    assert not (tmp_path / "fetch").exists()
