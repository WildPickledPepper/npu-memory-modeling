"""Reproduce configuration searches through the public single-prediction path."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import runpy

import pytest

from mempred import ModelGraphSpec, TrainingPlan, prepare_configuration, run_prediction, search_configurations
from mempred.cli import main
from mempred.engine import _simulate_events
from mempred.static_model import effective_shape_after_tp_ep


SKILL = Path(__file__).resolve().parents[1] / "skills/npu-memory-modeling"
EX = SKILL / "examples"


def decoder():
    config = json.loads((EX / "qwen3_32b_config.json").read_bytes())
    config.update(hidden_size=16, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                  head_dim=8, intermediate_size=32, vocab_size=64)
    return runpy.run_path(str(SKILL.parent / "npu-memory-search/scripts/search_qwen3.py"))["build_graph"](config, 16)


def base(cards=4):
    return TrainingPlan(framework_profile="pytorch_2.10_fsdp2", world_size=cards, fsdp_size=cards)


def test_global_graph_local_shapes_communication_and_lifetimes():
    graph = ModelGraphSpec.from_dict(decoder())
    original = graph.to_dict()
    plan = replace(base(), tp_size=2, cp_size=2, fsdp_size=1)
    memory, _, _ = _simulate_events(graph, plan, None, {})
    events = {e.op: e for e in memory.events}
    shapes = {b.name: b.shape for b in memory.blocks}
    assert shapes["layer.0.q_proj"] == (1, 8, 16)
    assert shapes["layer.0.attn.scores"] == (1, 2, 8, 16)
    assert shapes["cp.all_gather.layer.0.attn.scores.1"] == (1, 2, 16, 8)
    assert shapes["tp.all_gather.lm_head"] == (1, 8, 64)
    assert "tp.all_reduce.layer.0.o_proj" in events
    assert "tp.all_reduce.dx.layer.0.q_proj" in events
    assert "cp.all_reduce.grad.layer.0" in events
    assert any(k.startswith("cp.reduce_scatter.") for k in events)
    assert graph.to_dict() == original


@pytest.mark.parametrize("choice", [
    dict(tp_size=2, cp_size=2, checkpoint="none", loss_tile_tokens=4, flash_attention=True),
    dict(tp_size=2, pp_size=2, checkpoint="all", pp_schedule="1f1b"),
    dict(cp_size=2, pp_size=2, checkpoint="none", pp_schedule="fill_drain", micro_batch=2),
])
def test_every_rank_matches_standalone_and_export(choice):
    raw = decoder()
    initial = deepcopy(raw)
    plan = base()
    result = search_configurations(raw, plan, space={k: [v] for k, v in choice.items()})
    best = result["best"]
    assert best, result["history"]
    exported = TrainingPlan.from_dict(json.loads(json.dumps(best["plan"])))
    for rank in range(4):
        single = run_prediction(raw, replace(plan, rank=rank), options=choice)
        stage = rank // (exported.tp_size * exported.cp_size) % exported.pp_size
        replay = run_prediction(best["graph"], replace(exported, rank=rank, pp_stage=stage))
        assert single.event_table == replay.event_table
        assert max(e["peak_bytes"] for e in single.event_table) == best["rank_peaks_bytes"][rank]
    assert raw == initial


def test_sequence_parallel_composes_with_cp_and_reuses_gather_buffer():
    graph = ModelGraphSpec.from_dict(decoder())
    original = graph.to_dict()
    plan = replace(base(), tp_size=2, cp_size=2, fsdp_size=1, sequence_parallel=True)
    memory, ledger, sweep = _simulate_events(graph, plan, None, {})
    events = {e.op: e for e in memory.events}
    shapes = {b.name: b.shape for b in memory.blocks}
    assert shapes["layer.0.q_proj"] == (1, 8, 16)
    assert shapes["sp.reduce_scatter.layer.0.o_proj"] == (1, 4, 16)
    assert shapes["sp.reduce_scatter.dx.layer.0.q_proj"] == (1, 4, 16)
    assert shapes["layer.0.q_proj.dgrad"] == (1, 8, 16)
    assert shapes["tp.all_gather.lm_head"] == (1, 8, 64)
    assert "tp.all_reduce.layer.0.o_proj" not in events
    assert "tp.all_reduce.dx.layer.0.q_proj" not in events
    assert "sp.all_gather.dw.layer.0.q_proj" in events
    assert sum(len(e.writes) for e in memory.events if e.op.startswith("sp.all_gather.")
               and not e.op.startswith("sp.all_gather.dx.")) == 1
    assert sweep.rows[-1]["after_bytes"] == ledger.resident_steady_bytes
    assert graph.to_dict() == original


def test_explicit_cp_lengths_keep_global_keys_and_local_queries():
    graph = ModelGraphSpec.from_dict(decoder())
    plan = replace(base(), cp_size=2, fsdp_size=2, cp_lengths=[6, 10])
    for rank, length in enumerate((6, 10, 6, 10)):
        memory, _, _ = _simulate_events(graph, replace(plan, rank=rank), None, {})
        shapes = {b.name: b.shape for b in memory.blocks}
        assert shapes["layer.0.q_proj"] == (1, length, 32)
        assert shapes["layer.0.attn.scores"] == (1, 4, length, 16)
        assert shapes["cp.all_gather.layer.0.attn.scores.1"] == (1, 4, 16, 8)
    with pytest.raises(ValueError, match="global sequence"):
        run_prediction(graph, replace(plan, cp_lengths=[3, 4]))


def test_sequence_parallel_cli_and_invalid_topology(tmp_path):
    from mempred import extract_facts, apply_facts
    cfg = tmp_path/"args.json"
    cfg.write_text(json.dumps({"args": ["--sequence-parallel", "--tensor-model-parallel-size", "2"]}))
    facts = extract_facts(tmp_path, config=cfg.name)
    assert apply_facts({}, facts)["sequence_parallel"] is True
    with pytest.raises(ValueError, match="Locked fact conflict"):
        apply_facts({"sequence_parallel": False}, facts)
    with pytest.raises(ValueError, match="sequence_parallel"):
        replace(base(), sequence_parallel=True)
    with pytest.raises(ValueError, match="divisible"):
        run_prediction(decoder(), replace(base(3), fsdp_size=1, tp_size=3, sequence_parallel=True))


def test_moe_and_dense_automatic_space():
    raw = json.loads((EX / "deepseek_mla_moe_4l_graph.json").read_bytes())
    moe = ModelGraphSpec.from_dict(raw)
    plan = replace(base(), tp_size=2, ep_size=2, fsdp_size=2)
    expert = next(p for p in moe.manifest.parameters if p.is_expert and p.tp_axis == "col")
    shape, _ = effective_shape_after_tp_ep(expert, plan)
    assert shape == (expert.shape[0] // 2, expert.shape[1] // 2, expert.shape[2])
    # Keep the six topology trials in one framework.
    result = search_configurations(raw, cards=4, space="auto", budget=6, allow_offload=True,
                                   capabilities={"framework": ["pytorch"]})
    assert result["evaluated"] == 6 and not result["complete"]
    assert {"ep_size", "pp_size", "tp_size", "cp_size", "cpu_offload_params"} <= result["axes"].keys()
    for axis in ("ep_size", "pp_size", "tp_size", "cp_size"):
        assert any(r["choice"][axis] > 1 and "peak_bytes" in r for r in result["history"])
    direct = run_prediction(moe, plan)
    assert any("ep_disp" in e["op"] for e in direct.event_table)
    stressed, _, _ = _simulate_events(moe, replace(plan, ep_routing="upper_bound"), None, {})
    dispatch = stressed.ep_dispatches["layer.1.ep_disp"]
    assert dispatch["sent_rows"] == 4 * moe.dims["B"] * moe.dims["S"]
    assert dispatch["max_received_rows"] == 2 * dispatch["sent_rows"]
    shapes = {b.name: b.shape for b in stressed.blocks}
    assert shapes["layer.1.ep_disp.backward"][0] == dispatch["sent_rows"]
    assert shapes["layer.1.exp_gu"][0] == dispatch["max_received_rows"]
    dense = search_configurations(decoder(), cards=4, space="auto", budget=6)
    assert "ep_size" not in dense["axes"] and "cpu_offload_params" not in dense["axes"]
    assert {"flash_attention", "loss_tile_tokens", "async_reduce_scatter_overlap", "wrap_blocks"} <= dense["axes"].keys()


def test_fsdpturbo_expert_sharding_and_replay():
    raw = json.loads((EX / "deepseek_mla_moe_4l_graph.json").read_bytes())
    original = deepcopy(raw)
    plan = replace(base(), reduce_dtype="bf16")
    axis = "expert_fully_shard_parallel_size"
    space = {"framework": ["pytorch", "fsdpturbo"], "sharding_strategy": ["fsdp2"],
             "ep_size": [2], axis: [1, 2, 4]}
    report = search_configurations(raw, plan, space=space, prune=False)
    assert report["evaluated"] == report["prefiltered"] == 3
    rows = {t["choice"][axis]: t for t in report["history"] if t.get("framework") == "fsdpturbo"}
    assert rows[2]["peak_bytes"] < rows[1]["peak_bytes"]
    best = report["solutions"][str(report["framework_best_ids"]["fsdpturbo"])]
    exported = TrainingPlan.from_dict(json.loads(json.dumps(best["plan"])))
    assert exported.reduce_dtype == "bf16" and exported.fsdp_size == 4
    assert exported.unit_reduce_dtypes == {f"layer.{i}.fsdpturbo_experts": "fp32" for i in range(1, 4)}
    assert best["fsdpturbo"][axis] == 2
    for rank, peak in enumerate(best["rank_peaks_bytes"]):
        single = run_prediction(raw, replace(plan, rank=rank), options=best["choice"])
        replay = run_prediction(best["graph"], replace(exported, rank=rank))
        assert replay.event_table == single.event_table
        assert peak == max(e["peak_bytes"] for e in replay.event_table)
    auto = search_configurations(raw, plan, space="auto", budget=12, prune=False,
                                 capabilities={"framework": ["fsdpturbo"]})
    assert auto["axes"][axis] == [1, 2]
    assert any(t["choice"][axis] == 2 for t in auto["history"] if "peak_bytes" in t)
    # The two meshes share ranks. Dense TP must not divide the expert weight again.
    independent = search_configurations(raw, plan, space={
        "framework": ["fsdpturbo"], "sharding_strategy": ["fsdp2"], "tp_size": [2],
        "ep_size": [4], axis: [1]}, prune=False)["best"]
    local = TrainingPlan.from_dict(independent["plan"])
    expert = next(p for p in ModelGraphSpec.from_dict(independent["graph"]).manifest.parameters
                  if p.is_expert and p.tp_axis == "col")
    shape, _ = effective_shape_after_tp_ep(expert, local)
    assert local.fsdp_size == 2 and shape == (expert.shape[0] // 4, *expert.shape[1:])
    single = run_prediction(raw, plan, options=rows[1]["choice"], sensitivity=False)
    events = [r for r in single.event_table if r["step"] == 2]
    copies = [r for r in events if r["op"].startswith("fsdp.divide.")]
    assert copies
    for r in copies:
        unit = r["module"]
        assert unit.endswith(".fsdpturbo_experts")
        size = single.static_ledger.group_bytes[unit]["trainable_compute_elements"] * 4
        pos = events.index(r)
        assert events[pos-1]["op"] == "fsdp.reduce_output." + unit
        assert events[pos-1]["alloc_bytes"] == r["alloc_bytes"] == size
        assert events[pos+1]["op"] == "fsdp.copy_reduce_output." + unit
        assert events[pos+1]["free_bytes"] == size
        assert r["by_category_bytes"]["comm_buffer"] >= 2 * size
        assert r["by_category_bytes"]["grad_shard"] >= size
    assert not any(e["op"].startswith("fsdp.reduce_scatter.") and e["module"].endswith(".fsdpturbo_experts")
                   for e in events)
    multi = run_prediction(raw, plan, options=rows[2]["choice"], sensitivity=False)
    assert not any(e["op"].startswith("fsdp.divide.") for e in multi.event_table)
    assert any(e["op"].startswith("fsdp.reduce_scatter.") and e["module"].endswith(".fsdpturbo_experts")
               for e in multi.event_table)
    invalid = search_configurations(raw, replace(plan, compute_dtype="fp16"),
                                    space={"framework": ["fsdpturbo"], "ep_size": [2]})
    assert invalid["best"] is None and all("BF16" in t["rejected"] for t in invalid["history"])
    assert raw == original


def test_mindspeed_fused_rmsnorm_is_conditional_and_replayable():
    raw = decoder()
    before = deepcopy(raw)
    report = search_configurations(raw, base(), prune=False, space={
        "framework": ["megatron_core", "mindspeed"], "sharding_strategy": ["distributed_optimizer"],
        "use_fused_rmsnorm": [False, True]})
    assert report["evaluated"] == 3 and report["prefiltered"] == 1
    rows = {(r["framework"], r["choice"]["use_fused_rmsnorm"]): r
            for r in report["history"] if "peak_bytes" in r}
    normal = rows["mindspeed", False]
    fused = rows["mindspeed", True]
    assert normal["rank_peaks_bytes"] == rows["megatron_core", False]["rank_peaks_bytes"]
    plain = run_prediction(raw, base(), options=normal["choice"])
    result = run_prediction(raw, base(), options=fused["choice"])
    assert result.event_table != plain.event_table
    assert max(e["peak_bytes"] for e in result.event_table) == fused["rank_peaks_bytes"][0]
    assert raw == before
    auto = search_configurations(raw, cards=4, space="auto", budget=18, prune=False)
    assert any(r.get("framework") == "mindspeed" and r["choice"]["use_fused_rmsnorm"]
               for r in auto["history"] if "peak_bytes" in r)


def test_reject_invalid_shapes_both_paths():
    raw = decoder()
    node = next(n for n in raw["blocks"][1]["ops"] if n["id"].endswith("q_view"))
    node["attrs"]["shape"][-1] = 13
    with pytest.raises(ValueError, match="q_view.*element count"):
        run_prediction(raw, base())
    result = search_configurations(raw, base(), space={"tp_size": [1, 2]})
    assert result["rejected"] == 2
    assert all("element count" in row["rejected"] for row in result["history"])
    with pytest.raises(ValueError, match="KV_H"):
        run_prediction(decoder(), replace(base(), tp_size=4, fsdp_size=1))
    with pytest.raises(ValueError, match="Sequence"):
        run_prediction(decoder(), replace(base(3), cp_size=3, fsdp_size=1))


def test_cli_source_input_and_options(tmp_path):
    path = tmp_path / "tiny.py"
    path.write_text("from torch import nn\n"
                    "class Tiny(nn.Module):\n"
                    "    def __init__(self):\n"
                    "        super().__init__()\n"
                    "        self.fc = nn.Linear(8, 4)\n"
                    "    def forward(self, x):\n"
                    "        return self.fc(x)\n"
                    "raise RuntimeError('do not execute')\n")
    sig = tmp_path / "sig.json"
    sig.write_text(json.dumps(dict(class_name="Tiny", config={}, weight_dtype="bf16",
                                   inputs={"x": {"shape": [2, 8], "dtype": "bf16"}},
                                   loss="cross_entropy", labels_shape=[2])))
    model = ["--model-source", str(path), "--signature", str(sig)]
    out = tmp_path / "report.json"
    export = tmp_path / "plans"
    assert main(["search", *model, "--cards", "2", "--auto", "--budget", "2", "--out", str(out),
                 "--export-dir", str(export)]) == 0
    report = json.loads(out.read_bytes())
    assert report["model"] == "Tiny" and report["automatic"]
    assert report["screening_only"] and not (export / "minimum").exists()
    assert (export / "screening/minimum/choice.json").is_file()
    plan, opts = tmp_path / "base.json", tmp_path / "options.json"
    plan.write_text(json.dumps(report["base_plan"]))
    opts.write_text(json.dumps(report["best"]["choice"]))
    assert main(["predict", *model, "--plan", str(plan), "--options", str(opts),
                 "--out", str(tmp_path / "prediction")]) == 0
    pred = json.loads((tmp_path / "prediction/prediction_summary.json").read_bytes())
    assert pred["steady_peak"]["peak_bytes"] == report["best"]["steady_bytes"]


def test_cp_policy_is_part_of_single_prediction_and_search():
    from mempred import UnmodeledConfiguration
    raw = decoder()
    options = {"cp_size": 2}
    default = search_configurations(raw, base(), space={"cp_size": [2]})
    assert default["best"]["cp_policy"] == {"cp_comm_type": "all_gather", "source": "assumed"}
    result = search_configurations(raw, base(), space={"cp_size": [2], "cp_comm_type": ["p2p", "all_gather"]})
    assert result["unresolved"] == 1 and result["rejected"] == 0 and not result["complete"]
    assert "p2p" in result["history"][0]["unresolved"]
    best = result["best"]
    assert best["plan"]["cp_comm_type"] == "all_gather" and best["cp_policy"]["source"] == "plan"
    single = run_prediction(raw, base(), options={**options, "cp_comm_type": "all_gather"})
    assert best["peak_bytes"] == max(e["peak_bytes"] for e in single.event_table) == default["best"]["peak_bytes"]
    with pytest.raises(UnmodeledConfiguration, match="p2p"):
        run_prediction(raw, base(), options={**options, "cp_comm_type": "p2p"})
    assert "cp_comm_type" not in base().to_dict()


def test_cp_policy_from_training_inputs_and_conflict(tmp_path):
    from mempred import apply_facts, extract_facts
    cfg = tmp_path / "config.json"
    trainer = tmp_path / "train.py"
    cfg.write_text(json.dumps({"args": ["--context-parallel-size=2", "--cp-comm-type", "p2p"]}))
    args_only = apply_facts({}, extract_facts(tmp_path, config=cfg.name))
    assert args_only["cp_size"] == 2 and args_only["cp_comm_type"] == "p2p"
    trainer.write_text("cfg = TransformerConfig(context_parallel_size=2, cp_comm_type='p2p')")
    facts = extract_facts(tmp_path, config=cfg.name, trainer=trainer.name)
    assert apply_facts({}, facts)["cp_comm_type"] == "p2p"
    assert len(facts["locked"]["cp_comm_type"]["sources"]) == 2
    trainer.write_text("cfg = TransformerConfig(cp_comm_type=['p2p', 'all_gather'])")
    with pytest.raises(ValueError, match="shared by all layers"):
        extract_facts(tmp_path, trainer=trainer.name)
    trainer.write_text("cfg = TransformerConfig(cp_comm_type='p2p')")
    cfg.write_text(json.dumps({"cp_comm_type": "all_gather"}))
    with pytest.raises(ValueError, match="Conflicting facts"):
        extract_facts(tmp_path, config=cfg.name, trainer=trainer.name)


def test_reuse_graph_only_for_unchanged_transformations():
    raw = decoder()
    cache = {}
    choice = {"checkpoint": "all", "flash_attention": True}
    g1, _ = prepare_configuration(raw, base(), choice, cache=cache)
    g2, plan = prepare_configuration(raw, base(), {**choice, "cp_size": 2}, cache=cache)
    assert g2 is g1 and plan.cp_size == 2
    tiled, _ = prepare_configuration(raw, base(), {**choice, "loss_tile_tokens": 4}, cache=cache)
    assert tiled is not g1 and tiled.blocks[0] is g1.blocks[0]
    assert g1.blocks[-1].ops[-1].op == "cross_entropy"


@pytest.mark.parametrize("settings", [
    {"context_parallel_size": 2, "context_parallel_algo": "ulysses_cp_algo"},
    {"args": ["--context-parallel-size", "2", "--context-parallel-algo", "ulysses_cp_algo"]},
    {"args": ["--context-parallel-size=2", "--context-parallel-algo=ulysses_cp_algo"]},
])
def test_mindspeed_cp_cannot_fall_back_to_kv_gather(tmp_path, settings):
    from mempred import UnmodeledConfiguration, apply_facts, extract_facts

    path = tmp_path / "training.json"
    path.write_text(json.dumps(settings))
    fields = apply_facts({}, extract_facts(tmp_path, config=path.name))
    assert fields["cp_comm_type"] == "ulysses_cp_algo"
    plan = replace(base(), fsdp_size=2, **fields)
    with pytest.raises(UnmodeledConfiguration, match="ulysses_cp_algo"):
        run_prediction(decoder(), plan)
    report = search_configurations(decoder(), plan, space={})
    assert report["unresolved"] == 1 and not report["complete"] and report["best"] is None
