"""Cross-entry regressions. All cases use synthetic inputs and no target measurements."""
from dataclasses import replace
import json
from pathlib import Path
import runpy

import pytest

from mempred import (ModelGraphSpec, TrainingPlan, extract_facts, predict, predict_rank,
                     prepare_candidate, prepare_prediction_context, run_prediction, search_configurations)
from mempred.cli import main
from mempred.configuration import _AXES


SKILLS = Path(__file__).resolve().parents[1] / "skills"
EX = SKILLS / "npu-memory-modeling/examples"
PLAN = TrainingPlan(framework_profile="pytorch_2.10_fsdp2", world_size=4, fsdp_size=4)


def dense():
    config = json.loads((EX / "qwen3_32b_config.json").read_bytes())
    config.update(hidden_size=16, num_hidden_layers=2, num_attention_heads=4,
                  num_key_value_heads=2, head_dim=8, intermediate_size=32, vocab_size=64)
    build = runpy.run_path(str(SKILLS / "npu-memory-search/scripts/search_qwen3.py"))["build_graph"]
    return build(config, 16, batch=2)


def save(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


def tiny():
    return dict(dims={"B": 2, "S": 3},
                manifest=dict(name="projection", parameters=[dict(name="w", module_group="net", shape=[7, 7])]),
                inputs=[dict(name="x", shape=["B", "S", 7], requires_grad=True)],
                blocks=[dict(name="net", wrap_unit="net", inputs=["x"], outputs=["y"],
                             ops=[dict(id="proj", op="linear", inputs=["x"], params=["w"], outputs=["y"])]),
                        dict(name="loss", is_loss_block=True, inputs=["y"], outputs=["l"],
                             ops=[dict(id="loss", op="square_mean_loss", inputs=["y"], outputs=["l"])])])


@pytest.mark.parametrize("source", [
    {"args": ["--global-batch-size", "32", "--micro-batch-size=2"]},
    {"args": ["--global-batch-size=32", "--micro-batch-size", "2"], "grad_accum_steps": 1},
    {"global_batch_size": 32, "micro_batch_size": 2},
    {"args": ["--global-batch-size=32"]},
    {"grad_accum_steps": 4, "micro_batch_size": 2},
])
def test_fixed_batch_all_entries(tmp_path, source):
    graph = tiny()
    cfg = dict(world_size=4, fsdp_size=4, **source)
    save(tmp_path / "train.json", cfg)
    facts = extract_facts(tmp_path, config="train.json")
    options = dict(facts=facts, evidence_root=tmp_path)
    raw_plan = dict(framework_profile=PLAN.framework_profile, world_size=4, fsdp_size=4)
    args = ["--model-graph", save(tmp_path / "model.json", graph),
            "--plan", save(tmp_path / "plan.json", raw_plan), "--config", "train.json",
            "--evidence-root", str(tmp_path)]
    ctx = prepare_prediction_context(graph, PLAN, **options)
    other = prepare_prediction_context(graph, raw_plan, **options)
    expected = run_prediction(graph, replace(PLAN, grad_accum_steps=4))
    for choice in (None, {}, {"micro_batch": 2}, {"micro_batch": 1},
                   {"micro_batch": 2, "fsdp_size": 4, "fwd_prefetch": 0}):
        micro = (choice or {}).get("micro_batch", 2)
        point = prepare_candidate(ctx, choice)
        direct = predict_rank(point, rank=0)
        assert point.plan.grad_accum_steps == 8 // micro
        assert point.resolved_config["global_batch"] == 32
        assert direct.event_table == predict_rank(other, choice).event_table
        assert direct.event_table == run_prediction(graph, PLAN, options=choice, **options).event_table
        if micro == 2:
            assert direct.event_table == expected.event_table
            assert not point.resolved_config["overrides"]
        else:
            assert point.resolved_config["overrides"]["graph:B"] == {"original": 2, "candidate": 1}
    assert main(["predict", *args, "--out", str(tmp_path / "single")]) == 0
    result = json.loads((tmp_path / "single/prediction_summary.json").read_bytes())
    assert result["plan_summary"]["grad_accum_steps"] == 4
    assert result["steady_peak"]["peak_bytes"] == expected.steady_peak["peak_bytes"]
    assert main(["search", *args, "--space", save(tmp_path / "space.json", {"micro_batch": [1, 2]}),
                 "--no-prune", "--out", str(tmp_path / "search.json")]) == 0
    search = json.loads((tmp_path / "search.json").read_bytes())
    assert search["global_batch"] == 32 and search["evaluated"] == 2
    for row in search["history"]:
        assert row["grad_accum_steps"] * row["micro_batch"] == 8
        assert row["rank_peaks_bytes"] == predict(ctx, row["choice"])["rank_peaks"]


def test_intentional_override_and_conflicts(tmp_path):
    graph = dense()
    cfg = dict(world_size=4, args=["--global-batch-size=32", "--micro-batch-size=2"])
    save(tmp_path / "train.json", cfg)
    facts = extract_facts(tmp_path, config="train.json")
    override = replace(PLAN, grad_accum_steps=1)
    ctx = prepare_prediction_context(graph, override, facts=facts, evidence_root=tmp_path)
    for choice in ({}, {"micro_batch": 2}, {"micro_batch": 1}):
        assert prepare_candidate(ctx, choice).resolved_config["global_batch"] == 8
    assert predict_rank(ctx).framework_profile["audit"]["comparison_inputs"]["issues"]
    for flags in (["--global-batch-size=16"], ["--global-batch-size"], ["--micro-batch-size=0"]):
        save(tmp_path / "train.json", dict(cfg, args=cfg["args"] + flags))
        with pytest.raises(ValueError):
            extract_facts(tmp_path, config="train.json")
    bad = prepare_prediction_context(graph, PLAN, global_batch=7)
    for choice in ({}, {"micro_batch": 2}, {"micro_batch": 1}):
        with pytest.raises(ValueError, match="divisible"):
            predict(bad, choice)


def test_fill_drain_source_overrides_placeholder_only_when_activated(tmp_path):
    cfg = dict(grad_accum_steps=1, pp_size=4, world_size=4, micro_batches_fill_drain=4)
    save(tmp_path / "cfg.json", cfg)
    source = tmp_path / "runner.py"
    source.write_text("from stages import train\ntrain()\n")
    (tmp_path / "stages.py").write_text("""
def train():
    for step in range(3):
        saved = []
        for i in range(4):
            saved.append(model(i))
        while saved:
            output = saved.pop()
            output.backward()
        opt.step()
""")
    facts = extract_facts(tmp_path, config="cfg.json", trainer="runner.py")
    assert facts["locked"]["grad_accum_steps"]["value"] == 4
    assert facts["derived"]["config:grad_accum_steps"]["value"] == 1
    source.write_text("from stages import train\n")
    inactive = extract_facts(tmp_path, config="cfg.json", trainer="runner.py")
    assert inactive["locked"]["grad_accum_steps"]["value"] == 1


CHOICES = [
    dict(micro_batch=1, fsdp_size=2, reshard_after_forward=False, fwd_prefetch=1,
         bwd_prefetch=0, async_reduce_scatter_overlap=False),
    dict(checkpoint="all", activation_offload=True, cpu_offload_optimizer=True, cpu_offload_params=True),
    dict(framework="pytorch", sharding_strategy="ddp", gradient_as_bucket_view=False),
    dict(framework="deepspeed", sharding_strategy="zero2", cpu_offload_optimizer=True),
    dict(tp_size=2, cp_size=2, cp_comm_type="all_gather", checkpoint="none", flash_attention=True,
         loss_tile_tokens=4),
    dict(pp_size=2, pp_schedule="fill_drain", pp_cuts=[1], micro_batch=1),
    dict(pp_size=2, pp_schedule="1f1b", pp_cuts="auto", checkpoint=1),
    dict(wrap_blocks=2, checkpoint="none"),
    dict(framework="mindspeed", sharding_strategy="distributed_optimizer", use_fused_rmsnorm=True),
    dict(framework="megatron_core", sharding_strategy="ddp"),
    dict(framework="fsdpturbo", sharding_strategy="fsdp2", ep_size=2, expert_fully_shard_parallel_size=2),
]


def test_axis_coverage():
    assert set().union(*CHOICES) == _AXES


@pytest.mark.parametrize("choice", CHOICES)
def test_materialized_and_exported_events_match(choice):
    graph = json.loads((EX / "deepseek_mla_moe_4l_graph.json").read_bytes()) if "ep_size" in choice else dense()
    ctx = prepare_prediction_context(graph, PLAN)
    candidate = prepare_candidate(ctx, choice)
    result = predict(candidate)
    report = search_configurations(ctx, space={k: [v] for k, v in choice.items()}, prune=False)
    assert report["evaluated"] == 1, report["history"]
    best = report["best"]
    assert best["rank_peaks_bytes"] == result["rank_peaks"]
    assert best["lower_bound_bytes"] == result["resident_lower_bound"]
    assert best["trigger"] == result["peak_attribution"]
    exported = TrainingPlan.from_dict(json.loads(json.dumps(best["plan"])))
    for rank, peak in enumerate(result["rank_peaks"]):
        stage = rank // (exported.tp_size * exported.cp_size) % exported.pp_size
        replay = run_prediction(best["graph"], replace(exported, rank=rank, pp_stage=stage))
        single = run_prediction(graph, replace(PLAN, rank=rank), options=choice)
        assert single.event_table == replay.event_table == predict_rank(candidate, rank=rank).event_table
        assert result["rank_lower_bounds"][rank] <= peak == max(r["peak_bytes"] for r in single.event_table)


def test_replica_dependent_mesh_recomputed_with_layout(tmp_path):
    (tmp_path / "trainer.py").write_text("class Trainer:\n"
        "    def setup(self):\n        self.applier = Wrap()\n        self.applier(model)\n")
    (tmp_path / "wrapper.py").write_text("class Wrap:\n"
        "    def __call__(self, model):\n        model = self.wrap(model)\n"
        "    def wrap(self, model):\n        return fully_shard_parallel_modules(model, self.parallel_state.get_hsdp_device_mesh())\n")
    (tmp_path / "state.py").write_text("class State:\n    def get_hsdp_device_mesh(self):\n"
        "        if self.device_mesh.get_group('dp_replicate').size() > 1:\n"
        "            return self.device_mesh['dp_replicate', 'dp_shard_cp']\n"
        "        else:\n            return self.device_mesh['dp_shard_cp']\n")
    facts = extract_facts(tmp_path, trainer="trainer.py", sources=["wrapper.py", "state.py"])
    ctx = prepare_prediction_context(dense(), PLAN, facts=facts, evidence_root=tmp_path)
    assert prepare_candidate(ctx).plan.fsdp_mesh_ndim == 1
    assert prepare_candidate(ctx, {"fsdp_size": 2}).plan.fsdp_mesh_ndim == 2
    assert prepare_candidate(ctx, {"fsdp_size": 4}).plan.fsdp_mesh_ndim == 1
    (tmp_path / "trainer.py").write_text("pass")
    unrelated = extract_facts(tmp_path, trainer="trainer.py", sources=["wrapper.py", "state.py"])
    assert "mesh:replica_axis" not in unrelated["derived"]


def test_symbolic_view_inferred_dimension_survives_serialization():
    raw = dense()
    raw["blocks"].insert(0, dict(name="reshape", inputs=["input_ids"], outputs=["flat"],
        ops=[dict(id="flatten", op="view", inputs=["input_ids"], outputs=["flat"], attrs={"shape": [-1]})]))
    graph = ModelGraphSpec.from_dict(raw)
    assert ModelGraphSpec.from_dict(graph.to_dict()) == graph
    raw["blocks"][0]["ops"][0]["attrs"]["shape"] = [-1, -1]
    with pytest.raises(ValueError, match="Invalid view"):
        ModelGraphSpec.from_dict(raw)
