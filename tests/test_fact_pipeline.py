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


def test_graph_from_constant_dictionary_keys(model):
    source, sig = model
    source.write_text(source.read_text().replace("cfg.width", "cfg['width']").replace("cfg.depth", "cfg['depth']"))
    assert graph_from_source(source, sig).manifest.summary()["device_parameter_elements"] == 1024
    source.write_text(source.read_text().replace("cfg['width']", "cfg[dynamic_key]"))
    with pytest.raises(ValueError, match="needs review"):
        graph_from_source(source, sig)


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
        spec.audit(plan)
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
    pending = _simulate(graph, plan, framework_spec=spec, **opts)
    assert pending.framework_profile["audit"]["pending_questions"]
    spec.data["evidence"]["optimizer"]["resolves"] = list(facts["questions"])
    with pytest.raises(ValueError, match="stale"):
        _simulate(graph, plan, framework_spec=spec, **opts)
    reviewed = spec.bind_review(plan)
    result = _simulate(graph, plan, framework_spec=reviewed, **opts)
    assert not result.framework_profile["audit"]["pending_questions"]


def test_end_to_end_unified_cli(tmp_path, model):
    src, sig = model
    signature = tmp_path / "sig.json"
    signature.write_text(json.dumps(sig), encoding="utf-8")
    graph = tmp_path / "graph.json"
    assert main(["extract-graph", "--model-source", str(src), "--signature", str(signature), "--out", str(graph)]) == 0
    plan = EX / "demo_plan.json"
    facts = tmp_path / "facts.json"
    assert main(["extract-facts", "--config", "demo_train_args.json", "--evidence-root", str(EX),
                 "--source", "demo_trainer.py", "--out", str(facts)]) == 0
    cmd = ["predict", "--plan", str(plan), "--framework-spec", str(EX / "demo_framework.json"),
           "--model-graph", str(graph), "--out", str(tmp_path / "bundle")]
    assert main(cmd) == 0
    first = json.loads((tmp_path / "bundle/prediction_summary.json").read_bytes())
    assert first["framework_profile"]["audit"]["unverified_plan_values"]
    assert main([*cmd, "--facts", str(facts), "--evidence-root", str(EX)]) == 0
    report = json.loads((tmp_path / "bundle/prediction_summary.json").read_text(encoding="utf-8"))
    assert report["framework_profile"]["facts"]["locked"]["master_dtype"]["value"] == "none"


def test_bare_preset_reports_assumptions_and_rejects_removed_flags(tmp_path, model):
    graph = graph_from_source(*model)
    plan = TrainingPlan(framework_profile="pytorch_2.x_single", sharding_strategy="none")
    audit = run_prediction(graph, plan).framework_profile["audit"]
    assert audit["assumptions"] and not audit["source_analysis"]["indexed_python"]
    for options in ({"require_evidence": False}, {"allow_assumptions": True}):
        with pytest.raises(TypeError):
            run_prediction(graph, plan, **options)
    with pytest.raises(ValueError, match="Diagnostic"):
        write_prediction_bundle(_simulate(graph, plan), tmp_path / "out")
    with pytest.raises(SystemExit):
        main(["predict", "--allow-assumptions", "--plan", str(EX / "sample_plan.json"), "--model-graph",
              str(EX / "qwen25_0.5b_graph.json"), "--out", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()


def test_prediction_validates_distinct_lookup_and_unchanged_sources(tmp_path, model, monkeypatch):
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
    opts = dict(facts=facts, evidence_root=tmp_path)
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
    result = run_prediction(graph, plan, source_lookup=lookup, **opts)
    assert result.framework_profile["audit"]["assumptions"]
    assert "mode" not in result.framework_profile["audit"]
    report = result.framework_profile["source_lookup"]
    assert report["backend"]["status"] == "fetch_failed"
    assert report["framework"]["status"] == "indexed_unverified"
    assert report["training"] == {"train.json": facts["files"]["train.json"]}
    paths = write_prediction_bundle(result, tmp_path / "bundle")
    assert json.loads(Path(paths["seal_json"]).read_bytes())["purpose"] == "prediction"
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


def test_trainer_citation_prefetch_observed_class_entry_and_cli_out(tmp_path, model):
    src, sig = model
    graph = graph_from_source(src, sig)
    (tmp_path / "cfg.json").write_text(
        json.dumps({
            "world_size": 1, "fsdp_size": 1, "weight_dtype": "bf16", "compute_dtype": "bf16",
            "embedding_backward_accum_dtype": "none",
            "grad_dtype": "bf16", "reduce_dtype": "bf16", "master_dtype": "none", "moment_dtype": "bf16",
            "optimizer": "adamw_foreach", "fwd_prefetch": 0, "bwd_prefetch": 0, "micro_batches_fill_drain": 4,
        }),
        encoding="utf-8",
    )
    trainer_py = tmp_path / "trainer.py"
    trainer_py.write_text(
        "class TrainEngine:\n"
        "    def train(self):\n"
        "        self.opt.zero_grad(set_to_none=True)\n",
        encoding="utf-8",
    )
    facts = extract_facts(tmp_path, config="cfg.json", trainer="trainer.py", entry="TrainEngine.train")
    assert facts["locked"]["zero_grad_set_to_none"]["value"] is True
    assert "bwd_prefetch" not in facts["locked"]
    assert "fwd_prefetch" not in facts["locked"]
    assert facts["derived"]["config:bwd_prefetch"]["value"] == 0
    assert facts["derived"]["config:fwd_prefetch"]["value"] == 0
    assert facts["derived"]["config:micro_batches_fill_drain"]["value"] == 4

    plan = TrainingPlan(
        framework_profile="custom:single",
        sharding_strategy="none",
        world_size=1,
        fsdp_size=1,
        bwd_prefetch=0,
        fwd_prefetch=0,
        optimizer="adamw_foreach",
        master_dtype="none",
        moment_dtype="bf16",
        reduce_dtype="bf16",
    )
    # Build FrameworkSpec citing ONLY trainer.py (passed via --trainer, not --source)
    rules = {
        "prefetch_forward": [],
        "pre_forward": [{"action": "bind", "name": "resident"}],
        "post_forward": [],
        "prefetch_backward": [],
        "pre_backward": [{"action": "bind", "name": "resident"}],
        "post_backward": [{"action": "publish", "name": "full_grad", "when": "has_grad"}],
        "final_callback": [],
        "before_optimizer": [],
        "after_optimizer": [],
    }
    draft = {
        "schema_version": "mempred-framework-v1",
        "framework": "TrainerCiteTest",
        "version": "1.0",
        "plan_sha256": __import__("mempred.framework_spec", fromlist=["_digest"])._digest(plan.to_dict()),
        "files": {"trainer.py": {"sha256": facts["files"]["trainer.py"], "lines": 3, "definitions": []}},
        "evidence": {
            k: {"status": "source_verified", "file": "trainer.py", "lines": [1, 3], "note": "cited via --trainer"}
            for k in ("placement", "schedule", "offload", "optimizer", *rules.keys())
        },
        "rules": rules,
    }
    spec = FrameworkSpec(draft, tmp_path).bind_review(plan)
    res = run_prediction(graph, plan, framework_spec=spec, facts=facts, evidence_root=tmp_path)
    assert res.framework_profile["audit"]["purpose"] == "prediction"

    plan_path = tmp_path / "plan.json"
    plan_path.write_text(
        json.dumps({
            "framework_profile": "custom:single",
            "sharding_strategy": "none",
            "world_size": 1,
            "fsdp_size": 1,
            "bwd_prefetch": 0,
            "fwd_prefetch": 0,
            "optimizer": "adamw_foreach",
            "master_dtype": "none",
            "moment_dtype": "bf16",
            "reduce_dtype": "bf16",
        }),
        encoding="utf-8",
    )
    graph_path = tmp_path / "graph.json"
    graph_path.write_text(json.dumps(graph.to_dict()), encoding="utf-8")
    ins_out = tmp_path / "inspect.json"
    static_out = tmp_path / "static.json"
    assert main(["inspect-source", "--train-script", str(trainer_py), "--out", str(ins_out)]) == 0
    assert main(["static", "--model-graph", str(graph_path), "--plan", str(plan_path), "--compact", "--out", str(static_out)]) == 0
    assert "training_script" in json.loads(ins_out.read_text(encoding="utf-8"))
    assert json.loads(static_out.read_text(encoding="utf-8"))["summary"]["device_parameter_elements"] == 1024


def test_cli_global_batch_size_unlocks_conflicting_grad_accum(tmp_path):
    cfg_conflict = {
        "world_size": 4,
        "tp_size": 2,
        "pp_size": 2,
        "cp_size": 1,
        "micro_batch_size": 1,
        "grad_accum_steps": 1,
        "args": ["--global-batch-size", "4", "--micro-batch-size=1", "--tensor-model-parallel-size", "2", "--pipeline-model-parallel-size", "2"],
    }
    (tmp_path / "conflict.json").write_text(json.dumps(cfg_conflict), encoding="utf-8")
    facts = extract_facts(tmp_path, config="conflict.json")
    assert facts["derived"]["cli:num_microbatches"]["value"] == 4
    assert facts["derived"]["config:grad_accum_steps"]["value"] == 1
    assert "grad_accum_steps" not in facts["locked"]
    assert any("num_microbatches=4" in q for q in facts["review"])
    assert apply_facts({"grad_accum_steps": 4}, facts)["grad_accum_steps"] == 4

    cfg_match = dict(cfg_conflict, grad_accum_steps=4)
    (tmp_path / "match.json").write_text(json.dumps(cfg_match), encoding="utf-8")
    facts_match = extract_facts(tmp_path, config="match.json")
    assert facts_match["locked"]["grad_accum_steps"]["value"] == 4
    assert facts_match["derived"]["cli:num_microbatches"]["value"] == 4
