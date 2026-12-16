"""Check gather windows and shard lifetimes independently of measured peaks."""

import pytest

from mempred import ModelGraphBuilder, ModelGraphSpec, RuntimeSpec, TrainingPlan, run_prediction


def _stack():
    b = ModelGraphBuilder("stack")
    x = b.add_input("x", (2, 16), requires_grad=True)
    for name in ("attn.1", "mlp.1", "attn.2", "mlp.2"):
        w = b.add_param(name + ".weight", name, (16, 16))
        with b.block(name, wrap_unit=name, inputs=(x,)):
            x = b.linear(x, w, id=name, out=name + ".out")
    with b.block("loss", is_loss_block=True, inputs=(x,)):
        b.square_mean_loss(x, id="loss")
    return b.build()


def test_interleaved_group_matches_manual_graph():
    graph = _stack()
    raw = graph.to_dict()
    templates = [
        {
            "name": name, "wrap_unit": name, "inputs": [src], "outputs": [name + ".out"],
            "ops": [{"op": "linear", "id": name, "inputs": [src],
                     "outputs": [name + ".out"], "params": [name + ".weight"]}],
        }
        for name, src in (("attn.{j}", "mlp.{j-1}.out"), ("mlp.{j}", "attn.{j}.out"))
    ]
    group = {
        "repeat": {"count": 2, "start": 1, "index_var": "j", "first_replace": {"mlp.0.out": "x"}},
        "blocks": templates,
    }
    raw["blocks"] = [group, raw["blocks"][-1]]
    assert ModelGraphSpec.from_dict(raw) == graph
    for invalid in ([], [group], [{"repeat": 3, "name": "nested"}]):
        with pytest.raises(ValueError, match="repeat group"):
            ModelGraphSpec.from_dict({**raw, "blocks": [{"repeat": 2, "blocks": invalid}]})


@pytest.mark.parametrize("forward,backward", [(0, 0), (1, 2), (2, 1), (9, 9)])
def test_window_order_depth_and_reuse(forward, backward):
    plan = TrainingPlan(framework_profile="pytorch_2.10_fsdp2", world_size=4, fsdp_size=4, fwd_prefetch=forward, bwd_prefetch=backward)
    result = run_prediction(_stack(), plan)
    events = [r for r in result.event_table if r["step"] == 2]
    names = ["attn.1", "mlp.1", "attn.2", "mlp.2"]
    for phase, order, depth, first_op in (
        ("forward", names, forward, "attn.1"),
        ("backward", names[::-1], backward, "mlp.2.backward"),
    ):
        rows = [r for r in events if r["phase"] == phase]
        gathers = [r["module"] for r in rows if r["op"].startswith(("fsdp.all_gather.", "fsdp.prefetch."))]
        assert gathers == order
        compute = next(r for r in rows if r["op"] == first_op)
        sizes = compute["by_category_bytes"]
        weight_bytes = 16 * 16 * 2
        if phase == "forward":
            assert sizes["gathered_weight"] == min(4, 1 + depth) * weight_bytes
        else:
            # Only the current unit has copied out. Lookahead owns AG results, not weights.
            assert sizes["gathered_weight"] == weight_bytes
            assert sizes.get("comm_buffer", 0) == min(3, depth) * weight_bytes
        if not depth:
            assert not any(r["op"].startswith("fsdp.prefetch.") for r in rows)
    assert events[-1]["after_bytes"] == result.static_ledger.resident_steady_bytes


@pytest.mark.parametrize("offload", [False, True])
def test_fsdp2_backward_copy_out_precedes_dw_and_reshard_precedes_reduce(offload):
    plan = TrainingPlan(framework_profile="pytorch_2.10_fsdp2", world_size=4, fsdp_size=4, cpu_offload_params=offload)
    assert plan.effective_bwd_prefetch == 1
    result = run_prediction(_stack(), plan)
    rows = [r for r in result.event_table if r["step"] == 2 and r["phase"] == "backward"]
    names = [r["op"] for r in rows]
    order = [
        "fsdp.prefetch.attn.1", "mlp.1.backward", "fsdp.alloc_all_gather_outputs.attn.1",
        "fsdp.free_ag_comm.attn.1", "attn.1.backward", "fsdp.reshard_bwd.attn.1",
        "fsdp.async_reduce_complete.attn.1", "fsdp.foreach_reduce.attn.1",
        "fsdp.reduce_scatter.attn.1", "fsdp.foreach_reduce.attn.1.to_dtype",
    ]
    if offload:
        order.append("fsdp.d2h_grad_shard.attn.1")
    assert [op for op in names if op in order] == order
    assert rows[names.index("fsdp.free_ag_comm.attn.1")]["free_bytes"] == 512
    assert rows[names.index("fsdp.reshard_bwd.attn.1")]["free_bytes"] == 512
    cast = rows[names.index("fsdp.foreach_reduce.attn.1.to_dtype")]
    sizes = cast["by_category_bytes"]
    assert "gathered_weight" not in sizes
    assert (sizes["full_grad"], sizes["comm_buffer"], sizes["grad_shard"]) == (512, 1024, 256)
    assert cast["alloc_bytes"] == 128
    if offload:
        assert sizes["staging"] == 128
        assert rows[names.index("fsdp.d2h_grad_shard.attn.1")]["free_bytes"] == 128


def test_offload_h2d_cast_uses_storage_dtype_and_same_dtype_reduce_skips_cast():
    plan = TrainingPlan(framework_profile="pytorch_2.10_fsdp2", world_size=4, fsdp_size=4, cpu_offload_params=True,
                        weight_dtype="fp32", compute_dtype="bf16", reduce_dtype="bf16")
    result = run_prediction(_stack(), plan)
    rows = result.event_table
    cast = next(r for r in rows if r["op"] == "h2d.cast.attn.1")
    assert cast["by_category_bytes"]["staging"] == 256 + 128
    assert cast["free_bytes"] == 256
    assert not any(r["op"].endswith(".to_dtype") for r in rows)
    assert rows[-1]["after_bytes"] == result.static_ledger.resident_steady_bytes


@pytest.mark.parametrize("offload,persistent", [(False, False), (True, False), (False, True)])
def test_single_replica_retains_only_explicitly_and_never_allreduces(offload, persistent):
    opts = dict(framework_profile="pytorch_2.10_fsdp2", world_size=4, fsdp_size=4, cpu_offload_params=offload, zero_grad_set_to_none=not persistent)
    assert not TrainingPlan(**opts).effective_hsdp_defer_sync
    plan = TrainingPlan.from_dict({**opts, "runtime_spec": {"defer_dp_allreduce_to_root": True}})
    result = run_prediction(_stack(), plan)
    rows = [r for r in result.event_table if r["step"] == 2]
    callback = next(r for r in rows if r["op"] == "fsdp.root_post_backward_final_callback")
    assert callback["by_category_bytes"]["grad_shard"] == 4 * 16 * 16 * 4 // 4
    assert callback["by_category_bytes"].get("gradient", 0) == (0 if offload else 4 * 16 * 16 * 2 // 4)
    assert not any("all_reduce" in r["op"] for r in rows)
    action = "d2h" if offload else "release_rs"
    assert sum(r["op"].startswith(f"fsdp.final_callback_{action}.") for r in rows) == 4
    assert all("grad_shard" not in r["by_category_bytes"] for r in rows if r["phase"] == "optimizer")
    assert rows[-1]["after_bytes"] == result.static_ledger.resident_steady_bytes


def test_deferred_same_dtype_reuses_shards_and_noreshard_reuses_weights():
    plan = TrainingPlan(
        framework_profile="pytorch_2.10_fsdp2", world_size=4, fsdp_size=4, grad_accum_steps=2, reduce_dtype="bf16",
        fwd_prefetch=2, bwd_prefetch=2, reshard_after_forward=False,
        runtime_spec=RuntimeSpec(defer_dp_allreduce_to_root=True),
    )
    result = run_prediction(_stack(), plan)
    rows = [r for r in result.event_table if r["step"] == 2]
    assert not any("to_dtype" in r["op"] for r in rows)
    assert not any(r["op"].startswith(("fsdp.prefetch.", "fsdp.all_gather.")) for r in rows if r["phase"] == "backward")
    assert sum(r["op"].startswith("grad.accumulate.") for r in rows) == 4
    assert rows[-1]["after_bytes"] == result.static_ledger.resident_steady_bytes


def test_fill_drain_defers_to_last_executed_backward():
    plan = TrainingPlan(
        framework_profile="pytorch_2.10_fsdp2", world_size=8, fsdp_size=4, pp_size=2, pp_stage=0, pp_schedule="fill_drain",
        pp_stage_groups={0: ("attn.1", "mlp.1"), 1: ("attn.2", "mlp.2")},
        grad_accum_steps=3, grad_sync_mode="last_microbatch",
        runtime_spec=RuntimeSpec(defer_dp_allreduce_to_root=True),
    )
    result = run_prediction(_stack(), plan)
    callbacks = [r for r in result.event_table if r["op"] == "fsdp.root_post_backward_final_callback"]
    assert [(r["step"], r["microbatch"]) for r in callbacks] == [(1, 1), (2, 1)]
    assert result.event_table[-1]["after_bytes"] == result.static_ledger.resident_steady_bytes


def test_invalid_window_and_defer_inputs():
    for field in ("fwd_prefetch", "bwd_prefetch"):
        for depth in (-1, 1.5, "2"):
            with pytest.raises(ValueError, match=field):
                TrainingPlan(**{field: depth})
    with pytest.raises(ValueError, match="defer_dp_allreduce_to_root"):
        RuntimeSpec.from_dict({"defer_dp_allreduce_to_root": "false"})
