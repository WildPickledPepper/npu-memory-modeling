"""Compare the guided queue against independent all-rank, all-event sweeps."""
from copy import deepcopy
from dataclasses import replace
from itertools import product
import json
from pathlib import Path

import pytest

from mempred import ModelGraphSpec, TrainingPlan, search_configurations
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
