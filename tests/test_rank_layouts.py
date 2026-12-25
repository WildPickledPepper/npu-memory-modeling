"""Rank-specific storage, communication and search behavior on small synthetic graphs."""
from dataclasses import replace
import json

import pytest

from mempred import (ModelGraphBuilder, TrainingPlan, compute_static_ledger, predict,
                     prepare_prediction_context, run_prediction, search_configurations)
from mempred.engine import _simulate_events
from mempred.optimizer import UnmodeledConfiguration
from mempred.storage_layout import tensor_partition


def linear_graph():
    b = ModelGraphBuilder("linear")
    w = b.add_param("w", "body", (5, 3), tp_axis="col")
    x = b.add_input("x", (2, 3), requires_grad=True)
    with b.block("body", inputs=(x,), wrap_unit="body"):
        y = b.linear(x, w, id="proj")
    with b.block("loss", inputs=(y,), is_loss_block=True):
        b.square_mean_loss(y)
    return b.build()


def experts():
    b = ModelGraphBuilder("experts")
    w = b.add_param("experts", "moe", (4, 8, 8), is_expert=True)
    x = b.add_input("tokens", (64, 8), requires_grad=True)
    with b.block("moe", inputs=(x,), wrap_unit="moe"):
        x = b.ep_all_to_all(x, id="send")
        x = b.grouped_matmul(x, w, out_dim=8, id="local")
        x = b.ep_all_to_all(x, direction="combine", id="return")
    with b.block("loss", inputs=(x,), is_loss_block=True):
        b.square_mean_loss(x)
    return b.build()


def test_axis_flat_and_empty_partitions():
    assert tensor_partition((5, 3), 4, 3, axis=0) == (0, 6)
    assert tensor_partition((5, 3), 4, 3, axis=None) == (3, 4)
    assert tensor_partition((5, 3), 2, 1, axis=1) == (5, 10)
    assert tensor_partition((5, 3), 2, 1, axis=-1) == (5, 10)


def test_all_rank_cli_writes_diagnostic_with_physical_devices(tmp_path):
    from mempred.cli import main
    (tmp_path/"graph.json").write_text(json.dumps(linear_graph().to_dict()))
    (tmp_path/"plan.json").write_text(json.dumps(dict(framework_profile="pytorch_2.10_fsdp2",
        world_size=4, fsdp_size=4, rank_order=[1, 2, 3, 0], rank_devices=[4, 5, 6, 7])))
    out = tmp_path/"result"
    assert main(["predict", "--model-graph", str(tmp_path/"graph.json"), "--plan", str(tmp_path/"plan.json"),
                 "--all-ranks", "--out", str(out)]) == 0
    report = json.loads((out/"ranks.json").read_bytes())
    assert report["worst_ranks"] == report["steady_worst_ranks"] == [1, 2]
    assert report["purpose"] == "diagnostic" and not (out/"seal.json").exists()
    assert [r["physical_device"] for r in report["ranks"]] == [4, 5, 6, 7]


def test_rank_permutation_placement_and_ties():
    graph = linear_graph()
    plan = TrainingPlan(framework_profile="pytorch_2.10_fsdp2", world_size=4, fsdp_size=4,
                        rank_order=[1, 2, 3, 0], rank_devices=[4, 5, 6, 7])
    report = predict(prepare_prediction_context(graph, plan))
    assert [r["physical_device"] for r in report["ranks"]] == [4, 5, 6, 7]
    assert [r["fsdp_rank"] for r in report["ranks"]] == [3, 0, 1, 2]
    assert report["worst_ranks"] == [1, 2]
    assert report["worst_rank"] == 1
    assert report["rank_spread_bytes"] == 24
    assert run_prediction(graph, replace(plan, rank=3)).device_id == 7
    assert TrainingPlan.from_dict({k: v for k, v in json.loads(json.dumps(plan.to_dict())).items()
                                   if k in TrainingPlan.__dataclass_fields__}) == plan
    with pytest.raises(ValueError, match="rank_order"):
        replace(plan, rank_order=[0, 1, 2, 2])


def test_uneven_tp_gather_and_search_preserve_global_width():
    model = linear_graph()
    plan = TrainingPlan(framework_profile="pytorch_2.x_single", sharding_strategy="none",
                        world_size=2, tp_size=2, tp_splits={"w": [1, 4]})
    for rank, width in enumerate((1, 4)):
        memory, ledger, _ = _simulate_events(model, replace(plan, rank=rank), None, {})
        sizes = {b.name: b.shape for b in memory.blocks}
        assert sizes["proj"] == (2, width)
        assert sizes["tp.all_gather.proj"] == (2, 5)
        assert ledger.y1_weight == width*3*2
    best = search_configurations(model, plan, space={"tp_size": [2]})["best"]
    assert best["worst_ranks"] == [1] and best["rank_spread_bytes"] > 0
    with pytest.raises(ValueError, match="invalid TP"):
        run_prediction(model, replace(plan, tp_splits={"w": [2, 2]}))


def test_uneven_ep_dataflow_and_reversed_backward():
    graph = experts()
    plan = TrainingPlan(framework_profile="pytorch_2.10_fsdp2", world_size=2, ep_size=2,
                        ep_expert_counts=[1, 3], ep_dispatch_splits={"send": [[8, 56], [16, 48]]})
    for rank, received in enumerate((24, 104)):
        g, ledger, _ = _simulate_events(graph, replace(plan, rank=rank), None, {})
        shapes = {b.name: b.shape for b in g.blocks}
        assert shapes["send"] == shapes["local"] == shapes["return.backward"] == (received, 8)
        assert shapes["return"] == shapes["send.backward"] == (64, 8)
        assert ledger.y1_weight == (1, 3)[rank]*8*8*2
    summary = predict(prepare_prediction_context(graph, plan))
    assert summary["worst_ranks"] == [1]
    with pytest.raises(UnmodeledConfiguration, match="empty expert"):
        _simulate_events(graph, replace(plan, ep_dispatch_splits={"send": [[64, 0], [64, 0]]}), None, {})
    with pytest.raises(UnmodeledConfiguration, match="routed input"):
        _simulate_events(graph, replace(plan, ep_dispatch_splits={"send": [[2, 2], [1, 3]]}), None, {})


def routed_experts(k, checkpoint=False):
    b = ModelGraphBuilder("routed")
    w = b.add_param("experts", "moe", (4, 32, 8), is_expert=True)
    x = b.add_input("tokens", (32, 8), requires_grad=True)
    scores = b.add_input("scores", (32, 4), requires_grad=True)
    with b.block("moe", inputs=(x, scores), wrap_unit="moe", checkpoint=checkpoint):
        _, indices = b.op("topk", inputs=(scores,), attrs={"k": k}, outputs=("weights", "indices"))
        rows = b.op("gather_rows", inputs=(x, indices))
        sent = b.ep_all_to_all(rows, id="send")
        y = b.grouped_matmul(sent, w, out_dim=32, id="local")
        y = b.ep_all_to_all(y, direction="combine", id="return")
    with b.block("loss", inputs=(y,), is_loss_block=True):
        b.square_mean_loss(y)
    return b.build()


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_ep_bound_matches_exhaustive_distinct_choices_and_inverse(k):
    from itertools import combinations
    graph = routed_experts(k, checkpoint=True)
    plan = TrainingPlan(framework_profile="pytorch_2.10_fsdp2", world_size=2, ep_size=2,
                        ep_routing="upper_bound", ep_expert_counts=[1, 3], rank_order=[1, 0])
    for rank, owned in enumerate(({1, 2, 3}, {0})):
        max_hits = max(len(owned.intersection(c)) for c in combinations(range(4), k))
        received = 2 * 32 * max_hits
        g, _, _ = _simulate_events(graph, replace(plan, rank=rank), None, {})
        assert g.ep_dispatches["send"]["max_received_rows"] == received
        shapes = {b.name: b.shape for b in g.blocks}
        assert shapes["send"] == shapes["recompute.send"] == (received, 8)
        assert shapes["local"] == shapes["return.backward"] == (received, 32)
        assert shapes["return"] == (32*k, 32)
        assert shapes["send.backward"] == (32*k, 8)


def test_ep_bound_diagnostic_and_search(tmp_path):
    from mempred import prepare_candidate
    from mempred.cli import main
    graph = routed_experts(2)
    opts = dict(framework_profile="pytorch_2.10_fsdp2", world_size=2, ep_size=2,
                ep_expert_counts=[1, 3])
    base = TrainingPlan(**opts)
    point = prepare_candidate(prepare_prediction_context(graph, base))
    before = predict(point)
    report = predict(point, include_ep_upper_bound=True)
    assert predict(point) == before and "ep_upper_bound" not in before
    upper = report["ep_upper_bound"]
    assert upper["peak_bytes"] > before["peak_bytes"]
    assert [r["dispatches"]["send"]["max_received_rows"] for r in upper["ranks"]] == [64, 128]
    plan = replace(base, ep_routing="upper_bound")
    direct = predict(prepare_prediction_context(graph, plan))
    assert direct["rank_peaks"] == [r["peak_bytes"] for r in upper["ranks"]]
    assert search_configurations(graph, plan, space={"ep_size": [2]})["best"]["peak_bytes"] == upper["peak_bytes"]
    graph.to_json(tmp_path/"g.json")
    (tmp_path/"p.json").write_text(json.dumps(opts))
    assert main(["predict", "--model-graph", str(tmp_path/"g.json"), "--plan", str(tmp_path/"p.json"),
                 "--all-ranks", "--out", str(tmp_path/"out")]) == 0
    cli = json.loads((tmp_path/"out/ranks.json").read_bytes())
    assert cli["ep_routing"] == "balanced" and cli["ep_upper_bound"] == upper


def test_ep_bound_covers_every_nonempty_destination_load():
    base = TrainingPlan(framework_profile="pytorch_2.10_fsdp2", world_size=2, ep_size=2,
                        ep_expert_counts=[1, 3])
    for k in range(1, 5):
        graph = routed_experts(k)
        bound = predict(prepare_prediction_context(graph, replace(base, ep_routing="upper_bound")))
        # Each of 64 tokens must visit rank 0 when k=4 and can visit it at most once.
        # Explicit splits require both destinations to be nonempty.
        for received in range(64 if k == 4 else 1, min(64, 64*k - 1) + 1):
            left = received // 2
            matrix = [[n, 32*k - n] for n in (left, received - left)]
            explicit = replace(base, ep_dispatch_splits={"send": matrix})
            for rank in range(2):
                _, _, sweep = _simulate_events(graph, replace(explicit, rank=rank), None, {})
                assert max(r["peak_bytes"] for r in sweep.rows) <= bound["rank_peaks"][rank]


def test_ep_bound_fallback_and_conflicting_inputs():
    plan = TrainingPlan(framework_profile="pytorch_2.10_fsdp2", world_size=2, ep_size=2,
                        ep_routing="upper_bound")
    g, _, _ = _simulate_events(experts(), plan, None, {})
    assert g.ep_dispatches["send"]["rule"] == "all_rows"
    assert g.ep_dispatches["send"]["max_received_rows"] == 128
    with pytest.raises(ValueError, match="ep_routing"):
        replace(plan, ep_dispatch_splits={"send": [[8, 56], [16, 48]]})
    with pytest.raises(ValueError, match="ep_routing"):
        replace(plan, ep_routing="guess")
    with pytest.raises(UnmodeledConfiguration, match="explicit dispatch"):
        _simulate_events(linear_graph(), plan, None, {})
    result = predict(prepare_prediction_context(linear_graph(), replace(plan, ep_routing=None)),
                     include_ep_upper_bound=True)
    assert result["status"] == "estimated" and result["ep_upper_bound"]["peak_bytes"] is None


@pytest.mark.parametrize("stage", [1, 2, 3])
def test_zero_uses_flat_extent_and_group_boundaries(stage):
    graph = linear_graph()
    plan = TrainingPlan(framework_profile=f"deepspeed_zero{stage}", sharding_strategy=f"zero{stage}",
                        world_size=3, fsdp_size=3, master_dtype="fp32", moment_dtype="fp32")
    for rank in range(3):
        local = replace(plan, rank=rank)
        ledger = compute_static_ledger(graph.manifest, local)
        size = 5 if stage == 3 else 6
        assert ledger.y3_optimizer == size*8
        assert ledger.y2_master == size*4
        assert ledger.y1_weight+ledger.y7_padding_meta == (10 if stage == 3 else 36)
        if stage < 3:
            assert ledger.storage_layouts[0]["local_padding"] == (0, 0, 3)[rank]
        result = run_prediction(graph, local, quick=True)
        assert result.event_table[-1]["after_bytes"] == ledger.resident_steady_bytes


def test_zero2_crosses_parameter_boundary_and_skips_empty_local_gradients():
    b = ModelGraphBuilder("partition")
    first = b.add_param("first", "left", (5, 3))
    second = b.add_param("second", "right", (2, 5))
    x = b.add_input("x", (4, 3))
    with b.block("left", wrap_unit="left", inputs=(x,)):
        y = b.linear(x, first)
    with b.block("right", wrap_unit="right", inputs=(y,)):
        z = b.linear(y, second)
    with b.block("loss", inputs=(z,), is_loss_block=True):
        b.square_mean_loss(z)
    graph = b.build()
    for rank, widths in enumerate(((10, 0), (5, 5), (0, 10))):
        plan = TrainingPlan(framework_profile="deepspeed_zero2", sharding_strategy="zero2",
                            world_size=3, fsdp_size=3, rank=rank, zero_ipg_elements=32)
        result = run_prediction(graph, plan, quick=True)
        assert tuple(result.static_ledger.group_bytes[u]["gradient_capacity"] for u in ("left", "right")) == (
            widths[0]*2, widths[1]*2)
        assert result.event_table[-1]["after_bytes"] == result.static_ledger.resident_steady_bytes


def test_pipeline_rank_order_and_noncontiguous_devices():
    plan = TrainingPlan(world_size=8, tp_size=2, pp_size=2, fsdp_size=2,
                        rank_order=[0, 1, 4, 5, 2, 3, 6, 7], rank_devices=[4, 5, 6, 7, 0, 1, 2, 3])
    layout = [replace(plan, rank=r) for r in range(8)]
    assert [p.pp_stage for p in layout] == [0, 0, 0, 0, 1, 1, 1, 1]
    assert [p.dp_rank for p in layout] == [0, 0, 1, 1, 0, 0, 1, 1]
    assert [p.tp_rank for p in layout] == [0, 1]*4
    assert [p.device_id for p in layout] == [4, 5, 6, 7, 0, 1, 2, 3]
