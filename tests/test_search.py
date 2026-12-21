"""Compare the guided queue against independent all-rank, all-event sweeps."""
from copy import deepcopy
from dataclasses import replace
from itertools import product
import json
from pathlib import Path

import pytest

from mempred import ModelGraphSpec, TrainingPlan, run_prediction, search_configurations
from mempred.cli import main
from mempred.engine import _simulate


EX = Path(__file__).resolve().parents[1] / "skills/npu-memory-modeling/examples"


@pytest.fixture
def model():
    raw = {"dims": {"B": 2}, "manifest": {"name": "tiny", "parameters": []},
           "inputs": [{"name": "x0", "shape": ["B", 1, 7], "requires_grad": True},
                      {"name": "labels", "shape": ["B", 1], "dtype": "int64"}], "blocks": []}
    for i in range(4):
        name = f"layer{i}"
        raw["manifest"]["parameters"].append({"name": name, "shape": [7, 7], "module_group": name})
        raw["blocks"].append({
            "name": name, "wrap_unit": name, "inputs": [f"x{i}"], "outputs": [f"x{i+1}"],
            "ops": [
                {"id": f"fc{i}", "op": "linear", "inputs": [f"x{i}"], "params": [name], "outputs": [f"h{i}"]},
                {"id": f"act{i}", "op": "silu", "inputs": [f"h{i}"], "outputs": [f"x{i+1}"]},
            ],
        })
    raw["blocks"].append({
        "name": "loss", "inputs": ["x4", "labels"], "outputs": ["loss"], "is_loss_block": True,
        "ops": [{"id": "loss", "op": "cross_entropy", "inputs": ["x4", "labels"], "outputs": ["loss"]}],
    })
    return raw


def base():
    return TrainingPlan(framework_profile="pytorch_2.10_fsdp2", world_size=4, fsdp_size=2,
                        sharding_strategy="hsdp", bwd_prefetch=0)


STRATEGIES = {
    "ddp": ("pytorch_2.x_ddp", 1),
    "fsdp1": ("pytorch_2.10_fsdp1", 4),
    "fsdp2": ("pytorch_2.10_fsdp2", 4),
    "hsdp": ("pytorch_2.10_fsdp2", 2),
    "zero1": ("deepspeed_zero1", 4),
    "zero2": ("deepspeed_zero2", 4),
    "zero3": ("deepspeed_zero3", 4),
}


def test_strategy_peaks_match_independent_plans_and_option_replay(model):
    plan = replace(base(), grad_accum_steps=2, compute_dtype="fp16")
    space = {"sharding_strategy": list(STRATEGIES)}
    report = search_configurations(model, plan, space=space, prune=False)
    assert report["complete"] and report["evaluated"] == len(STRATEGIES)
    assert any(f["axis"] == "sharding_strategy" for f in report["feedback"])
    for row in report["history"]:
        strategy = row["choice"]["sharding_strategy"]
        profile, shard = STRATEGIES[strategy]
        assert (row["framework_profile"], row["fsdp_size"]) == (profile, shard)
        assert row["dp_size"] * row["micro_batch"] * row["grad_accum_steps"] == 16
        for rank, peak in enumerate(row["rank_peaks_bytes"]):
            independent = replace(plan, rank=rank, framework_profile=profile,
                                  sharding_strategy=strategy, fsdp_size=shard)
            expected = run_prediction(model, independent)
            replay = run_prediction(model, replace(plan, rank=rank), options=row["choice"])
            assert replay.event_table == expected.event_table
            assert peak == max(e["peak_bytes"] for e in expected.event_table)
    for solution in report["solutions"].values():
        exported = TrainingPlan.from_dict(solution["plan"])
        assert exported.sharding_strategy == solution["choice"]["sharding_strategy"]
        assert exported.compute_dtype == plan.compute_dtype and exported.optimizer == plan.optimizer
        assert exported.trainable_scope == plan.trainable_scope
        assert exported.framework_profile == STRATEGIES[exported.sharding_strategy][0]


@pytest.mark.parametrize("mode", [None, "auto"])
def test_strategy_seeds_from_ddp_and_capabilities(model, mode):
    ddp = TrainingPlan(framework_profile="pytorch_2.x_ddp", sharding_strategy="ddp",
                       world_size=4, gradient_as_bucket_view=True)
    # Six initial trials per framework cover these seven strategies and both FSDP1 modes.
    result = search_configurations(model, ddp, space=mode, budget=30, prune=False,
                                   capabilities={"framework": ["pytorch", "deepspeed"]})
    rows = [r for r in result["history"] if "peak_bytes" in r][:12]
    assert set(STRATEGIES) <= {r["sharding_strategy"] for r in rows}
    assert {r["reshard_after_forward"] for r in rows if r["sharding_strategy"] == "fsdp1"} == {False, True}
    restricted = search_configurations(model, cards=4, space=mode, budget=3, prune=False,
                                       capabilities={"sharding_strategy": ["zero2", "ddp"]})
    assert {r["sharding_strategy"] for r in restricted["history"] if "peak_bytes" in r} == {"zero2", "ddp"}


def test_strategy_constraints_and_group_sizes(model):
    report = search_configurations(model, base(), space={
        "sharding_strategy": ["ddp", "hsdp", "zero2"], "fsdp_size": [1, 2, 4],
        "reshard_after_forward": [True, False]}, prune=False)
    assert report["complete"] and report["prefiltered"] == 14
    assert report["predict_calls"] == 4
    assert {(r["sharding_strategy"], r["fsdp_size"]) for r in report["history"] if "peak_bytes" in r} == {
        ("ddp", 1), ("hsdp", 2), ("zero2", 4)}
    with pytest.raises(ValueError, match="sharding_strategy"):
        search_configurations(model, base(), space={"sharding_strategy": ["zero4"]})
    with pytest.raises(ValueError, match="framework_factory"):
        search_configurations(model, base(), space={"sharding_strategy": ["ddp"]},
                              framework_factory=lambda g, p: None)


PINS = {"pytorch": "2.10", "deepspeed": "0.19.9", "fsdpturbo": "0.1.0",
        "megatron_core": "0.12.1", "mindspeed": "26.1.0_core_r0.12.1"}


def test_framework_branches_and_all_rank_replay(model):
    plan = replace(base(), master_dtype="fp32", moment_dtype="fp32")
    r = search_configurations(model, plan, space={"framework": list(PINS)}, prune=False)
    assert r["complete"] and r["framework_versions"] == PINS
    assert r["predict_calls"] == r["evaluated"] == 13
    expected = {"pytorch": {"fsdp1", "fsdp2", "hsdp", "ddp"},
                "deepspeed": {"zero1", "zero2", "zero3"},
                "fsdpturbo": {"fsdp2", "hsdp"},
                "megatron_core": {"distributed_optimizer", "ddp"},
                "mindspeed": {"distributed_optimizer", "ddp"}}
    for framework, rid in r["framework_best_ids"].items():
        rows = [row for row in r["history"] if row.get("framework") == framework]
        assert {row["sharding_strategy"] for row in rows} == expected[framework]
        assert {row["framework_version"] for row in rows} == {PINS[framework]}
        solution = r["solutions"][str(rid)]
        assert solution["peak_bytes"] == min(row["peak_bytes"] for row in rows)
        exported = TrainingPlan.from_dict(json.loads(json.dumps(solution["plan"])))
        assert exported.resolved_runtime_spec().version == PINS[framework]
        assert (exported.master_dtype, exported.moment_dtype) == ("fp32", "fp32")
        for rank, peak in enumerate(solution["rank_peaks_bytes"]):
            single = run_prediction(model, replace(plan, rank=rank), options=solution["choice"])
            replay = run_prediction(solution["graph"], replace(exported, rank=rank))
            assert single.event_table == replay.event_table
            assert max(e["peak_bytes"] for e in single.event_table) == peak
        if framework in ("megatron_core", "mindspeed"):
            distributed = next(row for row in rows if row["sharding_strategy"] == "distributed_optimizer")
            ddp = next(row for row in rows if row["sharding_strategy"] == "ddp")
            def ledger(row):
                return run_prediction(model, plan, options=row["choice"]).static_ledger
            a, b = ledger(distributed), ledger(ddp)
            assert a.y1_weight == b.y1_weight and a.y4_grad_buffer == b.y4_grad_buffer > 0
            assert a.y2_master < b.y2_master and a.y3_optimizer < b.y3_optimizer


def test_framework_queues_cover_all_pins_before_adapting(model):
    result = search_configurations(model, cards=4, space="auto", budget=32, prune=False)
    allocation = result["framework_allocation"]
    assert allocation["base_quota"] == 2
    rows = [r for r in result["history"] if "peak_bytes" in r]
    assert [r["framework"] for r in rows[:10]] == result["axes"]["framework"] * 2
    assert {r["allocation_phase"] for r in rows[:10]} == {"base"}
    assert {r["allocation_phase"] for r in rows[10:]} == {"adaptive", "explore"}
    assert sum(b["evaluated"] for b in allocation["branches"]) == len(rows) == 32
    for b in allocation["branches"]:
        local = [r for r in rows if r["framework"] == b["name"]]
        assert len(local) == b["evaluated"]
        winner = result["history"][result["framework_best_ids"][b["name"]]]
        assert min(r["peak_bytes"] for r in local) == winner["peak_bytes"] == b["minimum_evaluated_peak_bytes"]
    for row in rows:
        if row["parent"] is not None:
            assert result["history"][row["parent"]]["choice"]["framework"] == row["framework"]


def test_fsdpturbo_native_mesh_and_pins(model, capsys):
    assert main(["framework-baselines", "--framework", "fsdpturbo"]) == 0
    inventory = json.loads(capsys.readouterr().out)
    rule = inventory["fsdpturbo@0.1.0/fsdp2"]
    assert rule["source_tag"] == "v26.2.0" and rule["inherits"] == "pytorch@2.10/fsdp2"
    assert rule["source_commit"] in rule["profile"]["source_references"][-1]
    r = search_configurations(model, cards=4, space="auto", budget=6,
                              capabilities={"framework": ["fsdpturbo"]}, allow_offload=True)
    assert r["framework_versions"] == {"fsdpturbo": "0.1.0"}
    assert set(r["axes"]["sharding_strategy"]) == {"fsdp2", "hsdp"}
    assert any(t["fsdpturbo"]["cpu_offload"] for t in r["history"] if "peak_bytes" in t)
    exported = TrainingPlan.from_dict(r["best"]["plan"])
    assert exported.has_replica_group and exported.fsdp_mesh_ndim == 2
    assert exported.resolved_runtime_spec().framework == "fsdpturbo"
    assert r["best"]["fsdpturbo"]["fsdp_implementation"] == "native"
    native = search_configurations(model, cards=4, space={"sharding_strategy": ["fsdp2"]})
    assert native["best"]["framework"] == "pytorch"
    assert "fsdp_mesh_ndim" not in native["best"]["plan"]


def test_framework_filters_versions_and_resume(model, monkeypatch):
    from mempred.frameworks.baselines import VERSIONS
    start = search_configurations(model, cards=4, space="auto", budget=6)
    assert set(start["framework_versions"]) == set(PINS)
    assert all(i is not None for i in start["framework_best_ids"].values())
    r = search_configurations(model, cards=4, space="auto", budget=4,
                              capabilities={"framework": ["deepspeed"]})
    assert r["axes"]["framework"] == ["deepspeed"]
    assert set(r["axes"]["sharding_strategy"]) == {"zero1", "zero2", "zero3"}
    assert "reshard_after_forward" not in r["axes"]
    assert all(row["framework"] == "deepspeed" for row in r["history"] if "peak_bytes" in row)
    offload = search_configurations(model, cards=4, space="auto", budget=20, allow_offload=True, prune=False)
    assert not any(row["choice"]["cpu_offload_params"] and row["choice"]["cpu_offload_optimizer"]
                   for row in offload["history"] if "peak_bytes" in row)
    assert any(row.get("framework") == "deepspeed" and row["choice"]["cpu_offload_optimizer"]
               and not row["choice"]["cpu_offload_params"] for row in offload["history"] if "peak_bytes" in row)
    for space in ({"framework": ["missing"]}, {"framework_version": ["2.10", "2.9"]}):
        with pytest.raises(ValueError):
            search_configurations(model, cards=4, space=space)
    monkeypatch.setitem(VERSIONS, "deepspeed", "other")
    with pytest.raises(ValueError, match="No framework baseline"):
        search_configurations(model, cards=4, space="auto", budget=10, resume_from=start)


def test_framework_baselines_are_model_independent_and_traceable(model, capsys):
    from mempred.frameworks.baselines import get_baseline
    assert main(["framework-baselines", "--framework", "mindspeed"]) == 0
    inventory = json.loads(capsys.readouterr().out)
    rule = get_baseline("mindspeed", "distributed_optimizer")
    assert inventory[rule.key]["inherits"] == "megatron_core@0.12.1/distributed_optimizer"
    assert inventory[rule.key]["review"] and inventory[rule.key]["profile"]["source_references"]
    with pytest.raises(ValueError, match="No framework baseline"):
        get_baseline("mindspeed", "distributed_optimizer", version="unknown")
    for dtype in ("bf16", "fp32"):
        plan = replace(base(), reduce_dtype=dtype)
        result = search_configurations(model, plan, space={"framework": ["mindspeed"]}, prune=False)
        assert result["framework_baselines"] == inventory
        for row in result["history"]:
            assert inventory[row["framework_baseline"]]["strategy"] == row["choice"]["sharding_strategy"]
        assert result["best"]["plan"]["main_grad_dtype"] == dtype
        result["framework_baselines"][rule.key]["review"].clear()
    assert rule.bind(replace(base(), main_grad_dtype="bf16", reduce_dtype="fp32"))["main_grad_dtype"] == "bf16"


def test_resume_invalidates_changed_framework_rules_even_at_same_version(model, monkeypatch):
    from mempred.frameworks import baselines
    space = {"framework": ["mindspeed"]}
    report = search_configurations(model, cards=4, space=space, budget=1)
    rule = baselines.get_baseline("mindspeed", "distributed_optimizer")
    changed = replace(rule, overlay=replace(rule.overlay, persistent_grad_buffer=False))
    monkeypatch.setitem(baselines._BASELINES, (rule.framework, rule.version, rule.strategy), changed)
    with pytest.raises(ValueError, match="same workload"):
        search_configurations(model, cards=4, space=space, resume_from=report)


def test_ddp_implementation_options_and_framework_export(tmp_path, model):
    (tmp_path / "model.json").write_text(json.dumps(model))
    space = {"framework": ["pytorch", "megatron_core", "deepspeed"],
             "sharding_strategy": ["ddp"], "gradient_as_bucket_view": [True, False]}
    (tmp_path / "space.json").write_text(json.dumps(space))
    out = tmp_path / "plans"
    assert main(["search", "--cards", "4", "--model-graph", str(tmp_path / "model.json"),
                 "--space", str(tmp_path / "space.json"), "--export-dir", str(out),
                 "--out", str(tmp_path / "report.json")]) == 0
    report = json.loads((tmp_path / "report.json").read_bytes())
    assert report["evaluated"] == report["prefiltered"] == 3
    assert report["framework_best_ids"]["deepspeed"] is None
    for f in ("pytorch", "megatron_core"):
        exported = TrainingPlan.from_json(out / f"framework_{f}" / "plan.json")
        assert exported.resolved_runtime_spec().version == PINS[f]
    assert not (out / "framework_deepspeed").exists()


def test_matches_cartesian_product_and_uneven_shards(model):
    before = deepcopy(model)
    space = {"checkpoint": ["none", "all"], "fsdp_size": [2, 4], "micro_batch": [1, 2],
             "reshard_after_forward": [False, True]}
    report = search_configurations(model, base(), space=space)
    assert report["complete"] and report["evaluated"] == 16 and report["global_batch"] == 8
    expected = {}
    for ckpt, shard, micro, reshard in product(*space.values()):
        raw = deepcopy(model)
        raw["dims"]["B"] = micro
        for b in raw["blocks"]:
            b["checkpoint"] = ckpt == "all"
        graph = ModelGraphSpec.from_dict(raw)
        plan = replace(base(), grad_accum_steps=2 // micro, fsdp_size=shard,
                       sharding_strategy="hsdp" if shard == 2 else "fsdp2", reshard_after_forward=reshard)
        peaks = []
        for rank in range(4):
            sim = _simulate(graph, replace(plan, rank=rank))
            peaks.append(max(e["peak_bytes"] for e in sim.event_table))
        expected[ckpt, shard, micro, reshard] = peaks
    assert any(len(set(p)) > 1 for p in expected.values())
    for r in report["history"]:
        ch = r["choice"]
        p = expected.pop(("all" if ch["checkpoint"] else "none", ch["fsdp_size"], ch["micro_batch"],
                          ch["reshard_after_forward"]))
        assert r["rank_peaks_bytes"] == p and r["peak_bytes"] == max(p) == p[r["worst_rank"]]
        assert r["micro_batch"] * r["dp_size"] * r["grad_accum_steps"] == 8
    assert not expected
    assert sorted(x["peak_bytes"] for x in report["history"])[:5] == [
        report["history"][i]["peak_bytes"] for i in report["top_ids"]]
    assert report["best"]["id"] == report["top_ids"][0]
    assert model == before


def test_budget_uses_peak_feedback_and_is_deterministic(model):
    for tensor in model["inputs"]:
        tensor["shape"][1] = 16
    space = {"fsdp_size": [2, 4], "micro_batch": [2, 1], "checkpoint": ["all", "none"]}
    a = search_configurations(model, base(), space=space, budget=2)
    b = search_configurations(model, base(), space=space, budget=2)
    assert a == b and not a["complete"] and a["remaining"] == 6
    origin, neighbor = a["history"]
    assert neighbor["parent"] == 0 and neighbor["changed_axis"] == "micro_batch"
    assert neighbor["targeted_bytes"] >= origin["trigger"]["by_category_bytes"]["activation"]
    assert a["best"]["peak_bytes"] <= origin["peak_bytes"]


def test_invalid_neighbors_do_not_hide_valid_combinations(model):
    space = {"activation_offload": [True], "checkpoint": ["none", "all", "all"],
             "fsdp_size": [3, 4], "micro_batch": [3, 1]}
    r = search_configurations(model, base(), space=space)
    assert r["complete"] and r["evaluated"] == 1 and r["rejected"] == 7
    assert r["best"]["choice"]["fsdp_size"] == 4
    assert r["best"]["plan"]["grad_accum_steps"] == 2


def test_capacity_no_solution_and_equal_boundary(model):
    r = search_configurations(model, cards=4, space={}, capacity_bytes=1)
    assert r["best"] is None and not r["top_ids"] and r["minimum_evaluated_id"] == 0
    peak = r["history"][0]["peak_bytes"]
    assert search_configurations(model, cards=4, space={}, capacity_bytes=peak)["best"]
    invalid = search_configurations(model, cards=4, space={"fsdp_size": [3]})
    assert invalid["best"] is None and invalid["minimum_evaluated_id"] is None
    assert invalid["rejected"] == 1 and invalid["history"][0]["rejected"]


def test_pp_stages_and_expert_constraints():
    raw = json.loads((EX / "deepseek_mla_moe_4l_graph.json").read_bytes())
    report = search_configurations(raw, cards=4, space={"pp_size": [2], "ep_size": [1, 2, 4], "fsdp_size": [2]})
    assert report["evaluated"] == 2 and report["rejected"] == 1
    best = report["best"]
    assert best["dp_size"] == 2 and best["grad_accum_steps"] == 2
    assert best["rank_sweeps"] >= 2
    graph = ModelGraphSpec.from_dict(best["graph"])
    plan = TrainingPlan.from_dict(best["plan"])
    for rank in range(4):
        result = _simulate(graph, replace(plan, rank=rank, pp_stage=rank % 2))
        assert best["rank_peaks_bytes"][rank] == max(r["peak_bytes"] for r in result.event_table)


@pytest.mark.parametrize("options", [
    {"cards": 0}, {"budget": False}, {"capacity_bytes": -1}, {"top_k": 0}, {"global_batch": 7},
    {"space": {"weight_dtype": ["int8"]}}, {"space": {"micro_batch": [0]}},
    {"space": {"fsdp_size": []}}, {"space": {"checkpoint": [["missing"]]}},
    {"space": {"reshard_after_forward": [1]}}, {"space": {"ep_size": [2]}},
])
def test_invalid_inputs(model, options):
    with pytest.raises(ValueError):
        search_configurations(model, base(), **options)


def test_fixed_shape_and_card_conflicts(model):
    with pytest.raises(ValueError, match="symbolic"):
        search_configurations(ModelGraphSpec.from_dict(model), base(), space={"micro_batch": [1]})
    with pytest.raises(ValueError, match="conflicts"):
        search_configurations(model, base(), cards=8)
    with pytest.raises(ValueError, match="two"):
        search_configurations(model, replace(base(), num_steps=1))
    model["blocks"].pop()
    with pytest.raises(ValueError, match="seed backward"):
        search_configurations(model, base())


def test_budget_limit_never_implies_no_feasible_solution(model):
    space = {"cpu_offload_params": [False, True]}
    r = search_configurations(model, base(), space=space)
    baseline, offload = r["history"]
    assert offload["peak_bytes"] < baseline["peak_bytes"]
    assert offload["peak_delta_from_parent_bytes"] == offload["peak_bytes"] - baseline["peak_bytes"]
    partial = search_configurations(model, base(), space=space, budget=1, capacity_bytes=offload["peak_bytes"])
    assert partial["best"] is None and not partial["complete"]
    full = search_configurations(model, base(), space=space, capacity_bytes=offload["peak_bytes"])
    assert full["top_ids"] == [1] and full["best"]["plan"]["cpu_offload_params"]


def test_checkpoint_subset_and_batch_cannot_change_weights(model):
    model["manifest"]["parameters"][0]["shape"][0] = "B+5"
    report = search_configurations(model, base(), space={"micro_batch": [1, 2], "checkpoint": [["layer2"]]})
    assert report["rejected"] == 1 and report["evaluated"] == 1
    assert "alter model parameters" in report["history"][1]["rejected"]
    assert [b["name"] for b in report["best"]["graph"]["blocks"] if b["checkpoint"]] == ["layer2"]


def test_rejects_invalid_pipeline_for_tied_weights():
    raw = json.loads((EX / "qwen25_0.5b_graph.json").read_bytes())
    report = search_configurations(raw, cards=4, space={"pp_size": [2], "fsdp_size": [2]})
    assert report["best"] is None and report["rejected"] == 1
    assert "contiguous" in report["history"][0]["rejected"]


def test_cli_and_round_trip(tmp_path):
    path = tmp_path / "nested" / "search.json"
    args = ["search", "--model-graph", str(EX / "qwen25_0.5b_graph.json"), "--cards", "4",
            "--budget", "2", "--out", str(path)]
    assert main(args) == 0
    report = json.loads(path.read_bytes())
    best = report["best"]
    assert not report["complete"] and report["assumptions"]
    graph = ModelGraphSpec.from_dict(best["graph"])
    plan = TrainingPlan.from_dict(best["plan"])
    assert max(r["peak_bytes"] for r in _simulate(graph, plan).event_table) == best["rank_peaks_bytes"][0]
    with pytest.raises(SystemExit):
        main(args)
    assert main([*args[:-1], str(tmp_path / "no-fit.json"), "--capacity-gib", "0.01"]) == 1


def test_pruning_preserves_three_objectives_and_top_k(model):
    # Large weights with tiny activations make the unsharded resident storage alone
    # more expensive than a fully sharded, simulated update.
    for i, p in enumerate(model["manifest"]["parameters"]):
        p["shape"] = [2048, 7 if i == 0 else 2048]
    space = dict(fsdp_size=[4, 1, 2], cpu_offload_params=[False, True], checkpoint=["none", "all"])
    plan = replace(base(), fsdp_size=4, sharding_strategy="fsdp2")
    full = search_configurations(model, plan, space=space, top_k=1, prune=False)
    result = search_configurations(model, plan, space=space, top_k=1)
    assert result["pruned"] > 0 and result["complete"]
    assert result["evaluated"] + result["pruned"] == result["space_size"]
    for row in full["history"]:
        assert row["lower_bound_bytes"] <= row["peak_bytes"]
    def selections(report):
        return {name: report["history"][i]["choice"] for name, i in report["recommendations"].items()}
    assert selections(full) == selections(result)
    assert not selections(result)["no_offload"]["cpu_offload_params"]
    assert selections(result)["minimum"]["cpu_offload_params"]
    limit = full["balanced_limit_bytes"]
    cost = lambda row: sum(row["cost_proxy"].values())
    assert cost(full["history"][full["recommendations"]["balanced"]]) == min(
        cost(row) for row in full["history"] if row["peak_bytes"] <= limit)


def test_host_budget_and_target_capabilities(model):
    space = {"cpu_offload_params": [False, True], "async_reduce_scatter_overlap": [True, False]}
    result = search_configurations(model, base(), space=space, host_capacity_bytes=1,
                                   capabilities={"async_reduce_scatter_overlap": [True]})
    assert result["evaluated"] == 1 and result["rejected"] == 3
    assert result["recommendations"] == {"minimum": 0, "no_offload": 0, "balanced": 0}
    assert any("Host budget" in x.get("rejected", "") for x in result["history"])
    host = search_configurations(model, base(), space={"activation_offload": [True], "checkpoint": [2]})
    assert host["recommendations"]["no_offload"] is None
    assert host["best"]["host_budget_used_bytes"] > 0
    assert sum(b["checkpoint"] for b in host["best"]["graph"]["blocks"]) == 2


def test_attention_and_tile_search_preserve_tied_manifest():
    raw = json.loads((EX / "qwen25_0.5b_graph.json").read_bytes())
    r = search_configurations(raw, cards=4, space={"loss_tile_tokens": [0, 128], "flash_attention": [False, True]})
    assert r["evaluated"] == 4
    assert r["history"][1]["changed_axis"] == "loss_tile_tokens"
    assert r["history"][1]["targeted_bytes"] > 0
    tiled = search_configurations(raw, cards=4, space={"loss_tile_tokens": [128], "flash_attention": [True]})
    graph = ModelGraphSpec.from_dict(tiled["best"]["graph"])
    assert graph.manifest == ModelGraphSpec.from_dict(raw).manifest
    assert graph.blocks[-1].ops[0].op == "chunked_cross_entropy"
    assert any(n.op == "flash_attention" for n in graph.blocks[1].ops)
    assert tiled["best"]["peak_bytes"] <= r["history"][0]["peak_bytes"]


def test_topology_cut_wrap_and_parallel_guard(model):
    wrapped = search_configurations(model, base(), space={"wrap_blocks": [2]})
    assert len(wrapped["best"]["graph"]["blocks"]) == 3
    assert len({p["module_group"] for p in wrapped["best"]["graph"]["manifest"]["parameters"]}) == 2
    pp = search_configurations(model, base(), space={"pp_size": [2], "pp_schedule": ["1f1b", "fill_drain"],
                                                      "pp_cuts": [[1], [0]]})
    assert pp["evaluated"] == pp["rejected"] == 2
    assert pp["best"]["plan"]["pp_stage_groups"]["0"] == ["layer0"]
    model["dims"].update(S=1, NH=3)
    for axis, message in (("tp_size", "NH"), ("cp_size", "Sequence")):
        r = search_configurations(model, base(), space={axis: [2]})
        assert message in r["history"][0]["rejected"]


def test_config_and_export_cli(tmp_path, model):
    cfg = {"seq_len": 1, "micro_batch_size": 1, "world_size": 4, "optimizer": "sgd",
           "trainable_scope": "head_only", "global_batch_size": 8}
    for t in model["inputs"]:
        t["shape"][1] = "S"
    model["dims"]["S"] = 2
    (tmp_path / "input.json").write_text(json.dumps(model))
    (tmp_path / "train.json").write_text(json.dumps(cfg))
    (tmp_path / "space.json").write_text("{}")
    out = tmp_path / "run"
    args = ["search", "--model-graph", str(tmp_path / "input.json"), "--config", "train.json",
            "--space", str(tmp_path / "space.json"), "--evidence-root", str(tmp_path),
            "--out", str(tmp_path / "result.json"), "--export-dir", str(out)]
    assert main(args) == 0
    plan = json.loads((out / "minimum/plan.json").read_bytes())
    assert plan["optimizer"] == "sgd" and plan["trainable_scope"] == "head_only"
    assert plan["grad_accum_steps"] == 2
    assert json.loads((out / "balanced/graph.json").read_bytes())["dims"] == {"S": 1, "B": 1}


def test_literal_trainer_workload_without_execution(model, tmp_path):
    from mempred.search_inputs import resolve_workload
    for t in model["inputs"]:
        t["shape"][1] = "S"
    model["dims"]["S"] = 1
    (tmp_path / "trainer.py").write_text(
        "def train():\n"
        "    seq_length = 12\n"
        "    opts = TrainingArguments(per_device_train_batch_size=1, gradient_accumulation_steps=3, fp16=True)\n"
        "    raise RuntimeError('must never run')\n")
    graph, plan, _, _ = resolve_workload(model, None, 4, None, tmp_path, None, "trainer.py", "train")
    assert graph["dims"] == {"B": 1, "S": 12}
    assert plan.compute_dtype == "fp16" and plan.grad_accum_steps == 3
    with pytest.raises(ValueError, match="Conflicting training precision"):
        resolve_workload(model, {"compute_dtype": "bf16"}, 4, None, tmp_path, None, "trainer.py", "train")


def test_gradient_and_change_size_in_priorities():
    from mempred.search import _priority
    row = {"peak_bytes": 1024, "trigger": {"by_category_bytes": {
        "gradient": 128, "full_grad": 256, "activation": 512}}}
    assert _priority(row, "fsdp_size", 2, 8)[0] < _priority(row, "fsdp_size", 2, 4)[0] < 1024
    assert _priority(row, "micro_batch", 4, 1)[0] < _priority(row, "micro_batch", 4, 2)[0]
    assert (_priority(row, "checkpoint", (), ("a", "b"), layers=2)[0]
            < _priority(row, "checkpoint", (), ("a",), layers=2)[0])


def test_auto_resume_checks_workload_and_recovers_order(model):
    start = search_configurations(model, base(), space="auto", budget=3)
    saved = json.loads(json.dumps(start))
    result = search_configurations(model, base(), space="auto", budget=10, resume_from=saved)
    fresh = search_configurations(model, base(), space="auto", budget=10)
    assert result["reused"] == 3 and result["screened"] > 0
    assert result["history"] == fresh["history"]
    assert result["recommendations"] == fresh["recommendations"]
    with pytest.raises(ValueError, match="same workload"):
        search_configurations(model, replace(base(), optimizer="sgd"), space="auto", resume_from=saved)


def test_resume_cli_preserves_report_and_simulation_budget(tmp_path, model):
    path = tmp_path / "model.json"
    path.write_text(json.dumps(model))
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    args = ["search", "--model-graph", str(path), "--cards", "4", "--auto"]
    assert main([*args, "--budget", "2", "--out", str(first)]) == 0
    before = first.read_bytes()
    assert main([*args, "--budget", "4", "--resume-from", str(first), "--out", str(second)]) == 0
    report = json.loads(second.read_bytes())
    assert report["evaluated"] == 4 and report["reused"] == 2 and before == first.read_bytes()


def test_cli_pause_on_unresolved(tmp_path, model):
    for tensor in model["inputs"]:
        tensor["shape"][1] = 2
    graph = tmp_path / "graph.json"
    graph.write_text(json.dumps(model))
    space = tmp_path / "space.json"
    space.write_text(json.dumps({"cp_size": [2], "cp_comm_type": ["p2p"]}))
    out = tmp_path / "paused.json"
    code = main(["search", "--model-graph", str(graph), "--cards", "4", "--space", str(space),
                 "--stop-on-unresolved", "--out", str(out)])
    assert code == 2
    report = json.loads(out.read_bytes())
    assert report["stop_reason"] == "unresolved_pause" and report["unresolved_ids"] == [0]
    assert report["history"][0]["choice"]["cp_comm_type"] == "p2p"
