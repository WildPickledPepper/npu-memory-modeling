"""Public prediction boundary, using only synthetic source and graph inputs."""
from copy import deepcopy
from hashlib import sha256
import json

import pytest

from mempred import (TrainingPlan, extract_facts, framework_capabilities, legal_shards,
                     predict, predict_rank, prepare_candidate, prepare_prediction_context, run_prediction)
import mempred.prediction as api
from mempred.framework_spec import AUDIT, PHASES, FrameworkSpec, _digest


@pytest.fixture
def model():
    return dict(dims={"B": 2, "S": 3},
                manifest=dict(name="mini", parameters=[dict(name="w", module_group="layer", shape=[7, 7])]),
                inputs=[dict(name="x", shape=["B", "S", 7], requires_grad=True)],
                blocks=[dict(name="layer", wrap_unit="layer", inputs=["x"], outputs=["y"], ops=[
                    dict(id="proj", op="linear", inputs=["x"], params=["w"], outputs=["h"]),
                    dict(id="act", op="silu", inputs=["h"], outputs=["y"])]),
                    dict(name="loss", inputs=["y"], outputs=["l"], is_loss_block=True,
                         ops=[dict(id="loss", op="square_mean_loss", phase="loss", inputs=["y"], outputs=["l"])])])


def base(world_size=4, **kwargs):
    return TrainingPlan(world_size=world_size, fsdp_size=world_size,
                        framework_profile="pytorch_2.10_fsdp2", **kwargs)


def fixture_report(root):
    config = dict(world_size=4, fsdp_size=4, micro_batch_size=2, seq_len=3,
                  args=["--global-batch-size", "8", "--micro-batch-size", "2"],
                  grad_accum_steps=1, hardware="910B2", gradient_checkpointing=False)
    (root / "train.json").write_text(json.dumps(config))
    return extract_facts(root, config="train.json")


def test_counterfactual_preserves_signed_inputs_and_matches_standalone(model, tmp_path):
    report = fixture_report(tmp_path)
    saved = deepcopy(report)
    ctx = prepare_prediction_context(model, base(), facts=report, evidence_root=tmp_path,
                                     training_requirements={"global_batch": 8, "world_size": 4, "seq_len": 3})
    choice = {"micro_batch": 1, "checkpoint": "all", "fsdp_size": 2}
    candidate = prepare_candidate(ctx, choice)
    assert candidate.plan.grad_accum_steps == 2
    assert candidate.resolved_config["checkpoint"] == ["layer"]
    pred = predict(candidate)
    assert pred == predict(ctx, choice)
    assert pred["resolved_config"]["global_batch"] == 8
    changes = pred["resolved_config"]["overrides"]
    for key in ("graph:B", "fsdp_size", "grad_accum_steps", "graph:gradient_checkpointing", "cli:num_microbatches"):
        assert key in changes
    for rank in range(4):
        single = run_prediction(model, base(rank=rank), facts=report, evidence_root=tmp_path, options=choice)
        detail = predict_rank(candidate, rank=rank)
        assert detail.event_table == single.event_table
        assert detail.framework_profile["facts"] == saved
        assert pred["rank_peaks"][rank] == max(e["peak_bytes"] for e in single.event_table)
    assert report == saved == ctx.facts
    assert predict(ctx)["resolved_config"]["dims"]["B"] == 2
    assert predict(ctx)["resolved_config"]["checkpoint"] == []
    (tmp_path / "train.json").write_text("{}")
    with pytest.raises(ValueError):
        predict(candidate)
    with pytest.raises(ValueError):
        prepare_prediction_context(model, base(), facts=report, evidence_root=tmp_path)


def test_no_events_before_bound_and_cache_isolation(model, monkeypatch):
    ctx = prepare_prediction_context(model, base())
    runs = []
    execute = api._execute_simulation

    def count(*args, **kwargs):
        assert kwargs["ledger"] is not None
        runs.append(args[1].rank)
        return execute(*args, **kwargs)

    monkeypatch.setattr(api, "_execute_simulation", count)
    point = prepare_candidate(ctx, {"cpu_offload_params": True, "cpu_offload_optimizer": True})
    assert point.static["cpu_memory_bytes"] > 0 and not runs
    result = predict(point)
    assert runs == list(range(4))
    assert 0 <= point.resident_lower_bound <= result["peak_bytes"]
    result["ranks"].clear()
    point.choice.clear()
    assert len(predict(point)["ranks"]) == len(runs) == 4
    assert point.resolved_config["choice"]["cpu_offload_params"]
    ctx.graph["dims"]["B"] = 4
    with pytest.raises(ValueError, match="context changed"):
        predict(point)


def test_catalog_matches_execution(model):
    catalog = framework_capabilities(dp=4)
    assert set(catalog) == {"pytorch", "deepspeed", "megatron_core", "mindspeed", "fsdpturbo"}
    json.dumps(catalog)
    for framework, record in catalog.items():
        for strategy, rule in record["strategies"].items():
            assert rule["source_references"] and rule["execution"]["runtime"] and rule["verification"]
            assert rule["parameters"]["fsdp_size"]["values"] == legal_shards(strategy, 4)
            ctx = prepare_prediction_context(model, base(1 if strategy == "none" else 4))
            choice = dict(framework=framework, sharding_strategy=strategy)
            point = prepare_candidate(ctx, choice)
            assert point.plan.sharding_strategy == rule["placement"]
            result = predict(point)
            assert result["peak_bytes"] == max(result["rank_peaks"])
            assert all(lo <= hi for lo, hi in zip(point.rank_lower_bounds, result["rank_peaks"]))
            json.dumps(result)
    with pytest.raises(ValueError):
        framework_capabilities("mindspeed", "ddp", version="unknown")


def test_no_stale_rules_and_new_source_affects_static_plan(tmp_path, model):
    original = fixture_report(tmp_path)
    (tmp_path / "ms.json").write_text(json.dumps(dict(args=[
        "--use-mcore-models", "--bf16", "--grad-reduce-in-bf16", "--ddp-bucket-size", "9", "--overlap-grad-reduce"])))
    ctx = prepare_prediction_context(model, base(fsdp_mesh_ndim=1, grad_bucket_elements=777),
        facts=original, evidence_root=tmp_path, framework_sources={"mindspeed": {"config": "ms.json"}})
    deepspeed = prepare_candidate(ctx, dict(framework="deepspeed", sharding_strategy="zero2"))
    assert deepspeed.plan.fsdp_mesh_ndim is deepspeed.plan.grad_bucket_elements is None
    assert deepspeed.resolved_config["backend"]["hardware"] == "910B2"
    assert any("no indexed source" in s for s in predict(deepspeed)["unresolved"])
    detail = predict_rank(deepspeed)
    assert detail.framework_profile["audit"]["source_hashes"] == {}
    target = prepare_candidate(ctx, dict(framework="mindspeed", sharding_strategy="distributed_optimizer"))
    assert target.plan.grad_bucket_elements == 9
    assert target.plan.main_grad_dtype == "bf16"
    assert target.plan.overlap_grad_reduce
    result = predict_rank(target)
    assert result.framework_profile["facts"] == original
    assert set(result.framework_profile["audit"]["source_hashes"]) == {"ms.json"}
    assert result.static_ledger.resident_steady_bytes == target.rank_lower_bounds[0]
    (tmp_path / "ms.json").write_text("{}")
    with pytest.raises(ValueError):
        predict(target)
    assert predict(deepspeed)["peak_bytes"] > 0


def test_illegal_vs_missing_evidence(tmp_path, model):
    ctx = prepare_prediction_context(model, base(), training_requirements={"micro_batch": 2})
    for choice in ({"weight_dtype": "fp32"}, {"world_size": 1}, {"micro_batch": 1}, {"micro_batch": 3},
                   {"sharding_strategy": "invalid"}):
        with pytest.raises(ValueError):
            predict(ctx, choice)
    report = fixture_report(tmp_path)
    report["locked"]["world_size"]["value"] = 2
    with pytest.raises(ValueError, match="Fact report"):
        prepare_prediction_context(model, base(), facts=report, evidence_root=tmp_path)
    ctx = prepare_prediction_context(model, base(), framework_factory=lambda graph, plan: None)
    missing = predict(ctx)
    assert missing["status"] == "unresolved" and missing["unresolved"]
    assert missing["peak_bytes"] is missing["resident_lower_bound"] is None


def test_source_model_is_checked_after_preparation(tmp_path):
    source = tmp_path / "model.py"
    source.write_text("import torch.nn as nn\nclass Net(nn.Module):\n"
                      "    def __init__(self):\n        self.fc = nn.Linear(7, 7)\n"
                      "    def forward(self, x):\n        return self.fc(x)\n")
    signature = dict(weight_dtype="bf16", inputs={"x": dict(shape=[2, 3, 7], dtype="bf16")},
                     loss="square_mean_loss")
    ctx = prepare_prediction_context(plan=base(), model_source=source, signature=signature)
    point = prepare_candidate(ctx)
    assert predict(point)["peak_bytes"] > 0
    smaller = prepare_candidate(ctx, {"micro_batch": 1})
    assert smaller.graph.inputs[0].shape == (1, 3, 7)
    assert smaller.plan.grad_accum_steps == 2
    assert smaller.graph.manifest == point.graph.manifest
    assert predict(smaller)["resolved_config"]["global_batch"] == 8
    source.write_text("pass")
    with pytest.raises(ValueError):
        predict(point)


def test_fixed_strategy_without_explicit_plan_and_target_source(model, tmp_path):
    (tmp_path / "ms.json").write_text(json.dumps({"args": [
        "--use-mcore-models", "--bf16", "--grad-reduce-in-bf16", "--ddp-bucket-size=64",
        "--overlap-grad-reduce"]}))
    context = prepare_prediction_context(model, training_requirements={
        "framework": "mindspeed", "sharding_strategy": "distributed_optimizer", "world_size": 4},
        framework_sources={"mindspeed": {"config": "ms.json"}}, evidence_root=tmp_path)
    point = prepare_candidate(context)
    assert point.plan.fsdp_size == 4
    assert point.plan.grad_bucket_elements == 64 and point.plan.main_grad_dtype == "bf16"
    assert predict(point)["resolved_config"]["framework"] == "mindspeed"
    with pytest.raises(ValueError, match="Fixed training requirement"):
        prepare_candidate(context, {"framework": "mindspeed", "sharding_strategy": "ddp"})
    fsdp1 = prepare_prediction_context(model, training_requirements={
        "framework": "pytorch", "world_size": 4, "sharding_strategy": "fsdp1"})
    assert prepare_candidate(fsdp1).plan.fsdp_size == 4


def test_static_rejects_missing_tp_layout_and_fixed_global_batch_conflict(model, tmp_path):
    report = fixture_report(tmp_path)
    with pytest.raises(ValueError, match="global_batch"):
        prepare_prediction_context(model, base(), facts=report, evidence_root=tmp_path, global_batch=16)
    ctx = prepare_prediction_context(model, base())
    with pytest.raises(api.UnmodeledConfiguration, match="tensor-parallel"):
        prepare_candidate(ctx, {"tp_size": 2})
    missing = predict(ctx, {"tp_size": 2})
    assert missing["resident_lower_bound"] is None and missing["peak_bytes"] is None
    assert missing["status"] == "unresolved"


def test_recheck_program_sources_on_cached_result(model, tmp_path):
    source = tmp_path / "trainer.py"
    source.write_text("def train(): pass\n")
    plan = TrainingPlan(framework_profile="custom:toy", sharding_strategy="none",
                        runtime_spec={"framework": "toy", "version": "1"})
    rules = {phase: [] for phase in PHASES}
    for phase in ("pre_forward", "pre_backward"):
        rules[phase] = [dict(action="bind", name="resident")]
    rules["post_backward"] = [dict(action="publish", name="full_grad")]
    spec = FrameworkSpec(dict(schema_version="mempred-framework-v1", framework="toy", version="1",
                              plan_sha256=_digest(plan.to_dict()), rules=rules,
                              files={source.name: {"sha256": sha256(source.read_bytes()).hexdigest()}},
                              evidence={k: dict(status="assumed", note="toy") for k in AUDIT}), tmp_path)
    ctx = prepare_prediction_context(model, plan, framework_spec=spec)
    point = prepare_candidate(ctx)
    assert predict(point)["peak_bytes"] > 0
    assert predict(ctx, {"micro_batch": 1})["status"] == "unresolved"
    source.write_text("def train(): return 1\n")
    with pytest.raises(ValueError, match="source changed"):
        predict(point)


def test_uneven_pipeline_uses_each_stage_and_preserves_requested_rank(model):
    model["manifest"]["parameters"].append(dict(name="out", module_group="head", shape=[23, 7]))
    model["blocks"].insert(1, dict(name="head", wrap_unit="head", inputs=["y"], outputs=["z"],
        ops=[dict(id="out", op="linear", inputs=["y"], params=["out"], outputs=["z"])]))
    model["blocks"][-1]["inputs"] = model["blocks"][-1]["ops"][0]["inputs"] = ["z"]
    ctx = prepare_prediction_context(model, base(rank=3))
    choice = dict(pp_size=2, pp_schedule="fill_drain")
    point = prepare_candidate(ctx, choice)
    result = predict(point)
    assert [row["stage"] for row in result["ranks"]] == [0, 1, 0, 1]
    assert len(set(point.rank_lower_bounds)) > 1
    assert result["peak_bytes"] == result["rank_peaks"][result["worst_rank"]]
    assert result["peak_attribution"]["rank"] == result["worst_rank"]
    assert predict_rank(point).rank == predict_rank(ctx, choice).rank == 3
    for rank in range(4):
        replay = run_prediction(model, base(rank=rank), options=choice)
        assert point.rank_lower_bounds[rank] <= result["rank_peaks"][rank]
        assert result["rank_peaks"][rank] == max(e["peak_bytes"] for e in replay.event_table)
