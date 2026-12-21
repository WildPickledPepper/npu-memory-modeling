"""Search must score the same counterfactual as a standalone prediction."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import pytest

from mempred import (TrainingPlan, extract_facts, predict, predict_rank, prepare_candidate,
                     prepare_prediction_context, search_configurations)
from mempred.cli import main


def dump(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return str(path)


@pytest.fixture
def graph():
    return dict(dims={"B": 2, "S": 16},
                manifest=dict(name="attention", parameters=[
                    dict(name="w", module_group="layer", shape=[8, 8])]),
                inputs=[dict(name="x", shape=["B", "S", 8], requires_grad=True)],
                blocks=[dict(name="layer", wrap_unit="layer", inputs=["x"], outputs=["y"], ops=[
                    dict(id="proj", op="linear", inputs=["x"], params=["w"], outputs=["q"]),
                    dict(id="transpose", op="transpose", inputs=["q"], outputs=["qt"],
                         attrs={"dim0": -1, "dim1": -2}),
                    dict(id="scores", op="matmul", inputs=["q", "qt"], outputs=["s"]),
                    dict(id="prob", op="softmax", inputs=["s"], outputs=["p"], attrs={"dim": -1}),
                    dict(id="context", op="matmul", inputs=["p", "q"], outputs=["y"])]),
                    dict(name="loss", inputs=["y"], outputs=["l"], is_loss_block=True,
                         ops=[dict(id="loss", op="square_mean_loss", phase="loss", inputs=["y"], outputs=["l"])])])


@pytest.fixture
def sources(tmp_path):
    dump(tmp_path / "base.json", dict(world_size=2, fsdp_size=2, micro_batch_size=2,
                                     grad_accum_steps=1, gradient_checkpointing=False, hardware="910B2"))
    dump(tmp_path / "core.json", {"args": ["--use-mcore-models", "--bf16", "--transformer-impl", "local",
                                            "--attention-dropout", "0.1", "--ddp-bucket-size=64",
                                            "--overlap-grad-reduce"]})
    (tmp_path / "dot_product_attention.py").write_text("""
class DotProductAttention:
    def __init__(self):
        self.attention_dropout = torch.nn.Dropout(self.config.attention_dropout)
    def forward(self, scores):
        attention_probs = self.scale_mask_softmax(scores, mask)
        attention_probs = self.attention_dropout(attention_probs)
        return torch.bmm(attention_probs, value)
""")
    return {"mindspeed": {"config": "core.json", "sources": ["dot_product_attention.py"]}}


def test_source_corrected_bounds_peaks_and_capacity(graph, sources, tmp_path):
    plan = TrainingPlan(world_size=2, fsdp_size=2, framework_profile="pytorch_2.10_fsdp2",
                        fsdp_mesh_ndim=1, reduce_dtype="bf16")
    facts = extract_facts(tmp_path, config="base.json")
    saved = deepcopy(facts)
    ctx = prepare_prediction_context(graph, plan, facts=facts, framework_sources=sources,
                                     evidence_root=tmp_path, global_batch=4)
    space = {"framework": ["mindspeed", "megatron_core"], "sharding_strategy": ["ddp"],
             "checkpoint": ["none", "all"], "micro_batch": [1, 2]}
    r = search_configurations(ctx, space=space, prune=False)
    assert r["complete"] and r["evaluated"] == 8
    for row in r["history"]:
        point = prepare_candidate(ctx, row["choice"])
        summary = predict(point)
        assert row["lower_bound_bytes"] == point.resident_lower_bound
        assert row["rank_lower_bounds"] == point.rank_lower_bounds
        assert row["rank_peaks_bytes"] == summary["rank_peaks"]
        assert row["trigger"] == summary["peak_attribution"]
        assert row["grad_accum_steps"] * row["micro_batch"] * row["dp_size"] == 4
        assert row["overrides"]["fsdp_size"] == {"original": 2, "candidate": 1}
        assert point.plan.fsdp_mesh_ndim is None
        if row["framework"] == "mindspeed":
            assert point.plan.main_grad_dtype == "fp32" and point.plan.grad_bucket_elements == 64
            assert row["source_events"]["0"]["attention_source"]["after"] == ["prob"]
        else:
            assert not row["source_events"] and point.plan.grad_bucket_elements is None
            assert any("no indexed source" in note for note in row["prediction_pending"])
        for i in range(2):
            detail = predict_rank(point, rank=i)
            assert row["rank_peaks_bytes"][i] == max(e["peak_bytes"] for e in detail.event_table)
            assert row["rank_lower_bounds"][i] == detail.static_ledger.resident_steady_bytes
    assert facts == saved
    single = {"framework": ["mindspeed"], "sharding_strategy": ["ddp"]}
    ref = predict(ctx, {k: v[0] for k, v in single.items()})
    plain = search_configurations(graph, plan, space=single)
    assert plain["best"]["peak_bytes"] < ref["peak_bytes"]
    limited = search_configurations(ctx, space=single, capacity_bytes=ref["peak_bytes"] - 1)
    assert limited["best"] is None and limited["minimum_evaluated_peak_bytes"] == ref["peak_bytes"]
    assert search_configurations(ctx, space=single, capacity_bytes=ref["peak_bytes"])["best"]


def test_resume_rejects_evidence_changes_and_missing_program_is_unresolved(graph, tmp_path, sources):
    space = {"framework": ["mindspeed"], "sharding_strategy": ["ddp"]}
    ctx = prepare_prediction_context(graph, training_requirements={
        "framework": "mindspeed", "world_size": 2, "sharding_strategy": "ddp"},
        framework_sources=sources, evidence_root=tmp_path)
    result = search_configurations(ctx, space=space)
    assert result["best"]["plan"]["grad_bucket_elements"] == 64
    restored = json.loads(json.dumps(result))
    assert search_configurations(ctx, space=space, resume_from=restored)["reused"] == 1
    dump(tmp_path / "core.json", {"args": []})
    with pytest.raises(ValueError):
        search_configurations(ctx, space=space, resume_from=restored)
    with pytest.raises(ValueError, match="same workload"):
        search_configurations(replace(ctx, facts=None, framework_sources={}), space=space, resume_from=restored)
    missing = search_configurations(graph, cards=2, space={}, framework_factory=lambda g, p: None,
                                    stop_on_unresolved=True)
    assert missing["unresolved"] == 1 and missing["stop_reason"] == "unresolved_pause"
    assert not missing["evaluated"] and missing["best"] is None
    assert "peak_bytes" not in missing["history"][0]


def test_search_evidence_cli_and_exports(graph, sources, tmp_path):
    facts = extract_facts(tmp_path, config="base.json")
    args = ["search", "--model-graph", dump(tmp_path / "graph.json", graph),
            "--facts", dump(tmp_path / "facts.json", facts),
            "--framework-sources", dump(tmp_path / "sources.json", sources),
            "--training-requirements", dump(tmp_path / "fixed.json", {"global_batch": 4}),
            "--space", dump(tmp_path / "space.json", {"framework": ["mindspeed"], "sharding_strategy": ["ddp"]}),
            "--export-dir", str(tmp_path / "out"), "--out", str(tmp_path / "report.json")]
    assert main(args) == 0
    report = json.loads((tmp_path / "report.json").read_bytes())
    out = tmp_path / "out/minimum"
    choice = json.loads((out / "choice.json").read_bytes())
    assert choice == report["best"]["choice"]
    assert json.loads((out / "resolved_config.json").read_bytes())["backend"]["hardware"] == "910B2"
    assert json.loads((out / "plan.json").read_bytes())["grad_bucket_elements"] == 64
    assert any(n["op"] == "dropout" for n in json.loads((out / "graph.json").read_bytes())["blocks"][0]["ops"])
    assert report["evidence_files"]["base"] == facts["files"]


def test_optimizer_source_and_locked_workload_reach_search(graph, tmp_path):
    (tmp_path / "optimizer.py").write_text("""
class Optimizer:
    def _copy_model_grads_to_main_grads(self):
        main_param.grad = model_param.main_grad.float()
""")
    dump(tmp_path / "train.json", {"world_size": 2, "micro_batch_size": 2, "global_batch_size": 8,
                                   "args": ["--global-batch-size", "8", "--micro-batch-size", "2"]})
    plan = dict(framework_profile="custom:core", sharding_strategy="ddp", main_grad_dtype="fp32",
                master_dtype="fp32", runtime_spec={"framework": "Megatron", "version": "0.12.1",
                                                  "persistent_grad_buffer": True})
    out = tmp_path / "out.json"
    assert main(["search", "--model-graph", dump(tmp_path / "graph.json", graph),
                 "--plan", dump(tmp_path / "plan.json", plan), "--evidence-root", str(tmp_path),
                 "--config", "train.json", "--source", "optimizer.py",
                 "--space", dump(tmp_path / "space.json", {"micro_batch": [1, 2]}), "--out", str(out)]) == 0
    r = json.loads(out.read_bytes())
    assert r["global_batch"] == 8 and r["evaluated"] == 2
    facts = extract_facts(tmp_path, config="train.json", sources=["optimizer.py"])
    ctx = prepare_prediction_context(graph, plan, evidence_root=tmp_path, facts=facts)
    for row in r["history"]:
        assert row["grad_accum_steps"] * row["micro_batch"] == 4
        assert row["source_events"]["0"]["optimizer_source"]["applied"]
        assert predict(ctx, row["choice"])["rank_peaks"] == row["rank_peaks_bytes"]


def test_search_uses_public_host_bytes_and_skips_pruned_simulations(graph, monkeypatch):
    import mempred.prediction as api
    ctx = prepare_prediction_context(graph, TrainingPlan(
        world_size=2, fsdp_size=2, framework_profile="pytorch_2.10_fsdp2"))
    space = {"cpu_offload_params": [False, True], "micro_batch": [1, 2]}
    point = prepare_candidate(ctx, {"cpu_offload_params": True, "micro_batch": 1})
    host = sum(point.static["rank_cpu_bytes"]) + sum(point.static["rank_gradient_capacity_bytes"])
    r = search_configurations(ctx, space=space, host_capacity_bytes=host - 1, prune=False)
    assert all("Host budget" in row["rejected"] for row in r["history"] if row["choice"]["cpu_offload_params"])
    calls = []
    execute = api._execute_simulation

    def counted(*args, **kwargs):
        calls.append(args[1].rank)
        return execute(*args, **kwargs)

    monkeypatch.setattr(api, "_execute_simulation", counted)
    graph["manifest"]["parameters"][0]["shape"] = [1024, 1024]
    graph["inputs"][0]["shape"][-1] = 1024
    graph["dims"]["S"] = 1
    plan = replace(ctx.plan, world_size=4, fsdp_size=4, cpu_offload_params=True,
                   master_dtype="fp32", moment_dtype="fp32")
    r = search_configurations(graph, plan, space={"fsdp_size": [1, 4], "cpu_offload_params": [False, True]},
                              capacity_bytes=8 * 1024**2, prune=True)
    assert r["pruned"] > 0 and len(calls) == 4 * r["evaluated"]


def test_qwen_entry_forwards_evidence(tmp_path, sources):
    skills = Path(__file__).resolve().parents[1] / "skills"
    cfg = json.loads((skills / "npu-memory-modeling/examples/qwen3_32b_config.json").read_bytes())
    cfg.update(hidden_size=16, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
               head_dim=4, intermediate_size=24, vocab_size=32)
    out = tmp_path / "run"
    subprocess.run([sys.executable, str(skills / "npu-memory-search/scripts/search_qwen3.py"),
                    "--model-config", dump(tmp_path / "model.json", cfg), "--cards", "2", "--sequence", "16",
                    "--auto", "--budget", "1", "--evidence-root", str(tmp_path), "--config", "base.json",
                    "--framework-sources", dump(tmp_path / "targets.json", sources),
                    "--capabilities", dump(tmp_path / "caps.json", {"framework": ["mindspeed"]}),
                    "--out", str(out)], check=True)
    best = json.loads((out / "search.json").read_bytes())["best"]
    assert best["framework"] == "mindspeed" and best["plan"]["grad_bucket_elements"] == 64
    assert best["resolved_config"]["backend"]["hardware"] == "910B2"
