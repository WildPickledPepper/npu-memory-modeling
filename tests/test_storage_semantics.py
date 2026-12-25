"""Synthetic ownership and scheduling examples. No measured peaks."""
from dataclasses import replace
import json

import pytest

from mempred import ModelGraphBuilder, TrainingPlan, run_prediction
from mempred.facts import extract_facts
from mempred.framework_spec import FrameworkSpec, AUDIT, PHASES, _digest
from mempred.frameworks.baselines import get_baseline
from mempred.review import review_framework
from mempred.static_model import compute_static_ledger


def graph(group=False):
    b = ModelGraphBuilder("toy")
    unit = "root" if group else "table"
    b.add_param("table", unit, (7, 3))
    proj = "root" if group else "proj"
    b.add_param("matrix", proj, (3, 3))
    xs = b.add_input("ids", (1, 2), dtype="int64")
    with b.block("embed", wrap_unit=unit, inputs=(xs,)):
        h = b.embedding(xs, "table", id="lookup")
    with b.block("proj", wrap_unit=proj, inputs=(h,)):
        y = b.linear(h, "matrix", id="project")
    with b.block("loss", inputs=(y,), is_loss_block=True):
        b.square_mean_loss(y)
    return b.build()


def program(tmp_path, plan, before=(), after=(), backward=(), final=()):
    rules = {phase: [] for phase in PHASES}
    for phase in ("pre_forward", "pre_backward"):
        rules[phase] = [dict(action="bind", name="resident")]
    rules["post_backward"] = [*backward, dict(action="publish", name="full_grad")]
    rules["before_optimizer"] = list(before)
    rules["after_optimizer"] = list(after)
    rules["final_callback"] = list(final)
    return FrameworkSpec(dict(schema_version="mempred-framework-v1", framework="toy", version="1",
                              plan_sha256=_digest(plan.to_dict()), files={}, rules=rules,
                              evidence={k: dict(status="assumed", note="toy") for k in AUDIT}), tmp_path)


def custom(dtype):
    return TrainingPlan(framework_profile="custom:core", sharding_strategy="ddp", main_grad_dtype=dtype,
                        runtime_spec={"framework": "Megatron", "version": "0.12.1", "persistent_grad_buffer": True})


def test_return_view_cast_and_nested_gradient_assignment(tmp_path):
    (tmp_path / "helper.py").write_text("def piece(g):\n    return g.view(-1)[2:6]\n")
    (tmp_path / "optim.py").write_text("""from helper import piece
class Core:
    def _copy_model_grads_to_main_grads(self):
        def copy(a, b):
            v = piece(a.main_grad)
            b.grad = v.float()
            self.tmp = v.contiguous()
            self.fresh = v.to(dtype=torch.float32, copy=True)
            self.packed = torch.cat([a.main_grad[:, :2], v]).float()
            self.layout = a.main_grad.float(memory_format=torch.contiguous_format)
        copy(model, master)
    def clear(self):
        self.tmp = None
""")
    facts = extract_facts(tmp_path, sources=["optim.py"])
    for dtype, outcome in [("fp32", "alias"), ("bf16", "allocate")]:
        paths = review_framework(custom(dtype), None, facts, tmp_path)["source_analysis"]["reference_paths"]
        effects = {r["member"]: [s["effect"] for s in r["storage_effects"]]
                   for r in paths if r.get("storage_effects")}
        assert effects["b.grad"] == ["alias", "alias", outcome]
        assert effects["self.tmp"][-1] == "unknown"
        assert effects["self.fresh"][-1] == "allocate"
        assert effects["self.packed"][-2:] == ["allocate", "unknown"]
        assert effects["self.layout"] == ["unknown"]


@pytest.mark.parametrize("dtype,amount", [("bf16", 120), ("fp32", 0)])
def test_cast_does_not_reallocate_same_dtype_and_clone_always_allocates(tmp_path, dtype, amount):
    plan = custom(dtype)
    spec = program(tmp_path, plan, before=[
        dict(action="cast", name="prepared", source="main_grad", dtype="fp32"),
        dict(action="clone", name="copy", source="prepared"),
        dict(action="release", name="prepared")], after=[dict(action="release", name="copy")])
    pred = run_prediction(graph(), plan, framework_spec=spec)
    rows = [r for r in pred.event_table if r["step"] == 2]
    assert sum(r["alloc_bytes"] for r in rows if r["op"].startswith("cast.")) == amount
    assert sum(r["alloc_bytes"] for r in rows if r["op"].startswith("clone.")) == 120
    assert rows[-1]["after_bytes"] == pred.static_ledger.resident_steady_bytes


def test_async_handle_retains_until_join_and_missing_wait_fails(tmp_path):
    plan = custom("bf16")
    events = [dict(action="clone", name="buf", source="full_grad"),
              dict(action="launch", name="req", source="buf", target="main_grad"),
              dict(action="release", name="buf")]
    spec = program(tmp_path, plan, backward=events, final=[dict(action="join", name="req", if_live="req")])
    result = run_prediction(graph(), plan, framework_spec=spec)
    rows = [r for r in result.event_table if r["step"] == 2]
    assert all(r["after_bytes"] == r["peak_bytes"] for r in rows if r["op"].startswith("release.buf"))
    assert sum(r["peak_bytes"] - r["after_bytes"] for r in rows if r["op"].startswith("join.req")) == 60
    with pytest.raises(ValueError, match="Unfinished collective"):
        run_prediction(graph(), plan, framework_spec=program(tmp_path, plan, backward=events))


def test_cannot_consume_inflight_output_through_alias(tmp_path):
    plan = custom("bf16")
    events = [dict(action="launch", name="req", source="main_grad", target="main_grad"),
              dict(action="alias", name="other", source="main_grad"),
              dict(action="clone", name="copy", source="other")]
    with pytest.raises(ValueError, match="join the collective"):
        run_prediction(graph(), plan, framework_spec=program(tmp_path, plan, backward=events))


@pytest.mark.parametrize("shards,replicas", [(3, 1), (6, 1), (3, 2)])
def test_fsdp2_local_optimizer_and_padded_collectives(shards, replicas):
    model = graph()
    plan = TrainingPlan(framework_profile="pytorch_2.10_fsdp2", sharding_strategy="hsdp" if replicas > 1 else "fsdp2",
                        world_size=shards*replicas, fsdp_size=shards, fsdp_mesh_ndim=2 if replicas > 1 else 1,
                        reduce_dtype="fp32", optimizer="adamw_foreach")
    local_moments = []
    for rank in range(plan.world_size):
        result = run_prediction(model, replace(plan, rank=rank), quick=True)
        ledger = result.static_ledger
        events = {r["op"]: r for r in result.event_table if r["step"] == 2}
        # Each tensor is independently chunked. Six ranks include wholly empty shards.
        table_rows = ([3, 3, 1] if shards == 3 else [2, 2, 2, 1, 0, 0])
        proj_rows = [1]*3 + [0]*(shards-3)
        idx = rank % shards
        logical = (table_rows[idx]+proj_rows[idx])*3
        packed = (table_rows[0]+proj_rows[0])*3
        assert ledger.y1_weight == logical*2
        assert ledger.y7_padding_meta == (packed-logical)*2
        assert ledger.y3_optimizer == logical*4
        assert ledger.model_state_capacity_bytes["gradient"] == packed*2
        local_moments.append(ledger.y3_optimizer)
        for name, rows in (("table", table_rows), ("proj", proj_rows)):
            group = ledger.group_bytes[name]
            assert group["optimizer_elements"] == group["logical_gradient_elements"] == rows[idx]*3
            assert group["padded_shard_elements"] == rows[0]*3
            assert events[f"fsdp.all_gather.{name}"]["alloc_bytes"] == rows[0]*3*shards*2
            assert events[f"fsdp.alloc_all_gather_outputs.{name}"]["alloc_bytes"] == rows[0]*3*shards*2
            assert events[f"fsdp.foreach_reduce.{name}"]["alloc_bytes"] == rows[0]*3*shards*4
            assert events[f"fsdp.reduce_scatter.{name}"]["alloc_bytes"] == rows[0]*3*4
            assert events[f"fsdp.foreach_reduce.{name}.to_dtype"]["alloc_bytes"] == rows[0]*3*2
        if logical:
            assert events["adamw._foreach_sqrt_and_update"]["alloc_bytes"] == logical*2
        else:
            assert "adamw._foreach_sqrt_and_update" not in events
        assert result.event_table[-1]["after_bytes"] == ledger.resident_steady_bytes
    assert sum(local_moments) == replicas*(7+3)*3*4


def test_fsdp2_pads_before_grouping_with_offload_and_frozen_weights():
    model = graph(group=True)
    model = replace(model, manifest=replace(model.manifest, parameters=(
        model.manifest.parameters[0], replace(model.manifest.parameters[1], trainable=False))))
    plan = TrainingPlan(framework_profile="pytorch_2.10_fsdp2", world_size=4, fsdp_size=4,
                        rank=3, cpu_offload_params=True, cpu_offload_optimizer=True)
    result = run_prediction(model, plan, quick=True)
    group = result.static_ledger.group_bytes["root"]
    assert group["gather_elements"] == (2+1)*3*4
    assert group["reduce_input_elements"] == 2*3*4
    assert group["optimizer_elements"] == 3
    assert result.static_ledger.cpu_resident_bytes == (2+1)*3*2 + 3*4
    staging = next(r for r in result.event_table if r["op"] == "h2d.staging.root")
    assert staging["alloc_bytes"] == (2+1)*3*2


def test_flat_handle_padding_and_shard_intersection():
    p = TrainingPlan(framework_profile="pytorch_2.10_fsdp1", sharding_strategy="fsdp1",
                     world_size=4, fsdp_size=4, fsdp_root_unit="root")
    results = [run_prediction(graph(True), replace(p, rank=i)) for i in range(4)]
    assert [r.static_ledger.y1_weight for r in results] == [16, 16, 16, 12]
    assert [r.static_ledger.y7_padding_meta for r in results] == [0, 0, 0, 4]
    layout, = results[2].static_ledger.storage_layouts
    assert [s["local_elements"] for s in layout["spans"]] == [5, 3]
    for r in results:
        alloc = {e["op"]: e["alloc_bytes"] for e in r.event_table}
        assert alloc["fsdp.all_gather.root"] == 64
        assert alloc["fsdp1.pad_flat_grad.root"] == 128
        assert alloc["fsdp1.reduce_scatter.root"] == 32


def test_bucket_threshold_padding_overlap_and_optimizer_barrier():
    p = TrainingPlan(framework_profile="pytorch_2.x_ddp", sharding_strategy="ddp", world_size=2,
                     grad_bucket_elements=9, grad_bucket_alignment=8, overlap_grad_reduce=True,
                     grad_sync_mode="last_microbatch", grad_accum_steps=2, gradient_as_bucket_view=True)
    res = run_prediction(graph(), p)
    assert res.static_ledger.y4_grad_buffer == (16 + 24) * 2
    rows = [r for r in res.event_table if r["step"] == 2]
    ops = [r["op"] for r in rows]
    assert ops.index("dp.all_reduce.launch.bucket.1") < ops.index("dp.wait.bucket.0")
    assert sum(r["alloc_bytes"] for r in rows if r["op"].startswith("dp.cast.")) == 160
    assert all(r["microbatch"] == 2 for r in rows if r["op"].startswith("dp."))
    assert ops.index("dp.wait.bucket.1") < next(i for i, r in enumerate(rows) if r["phase"] == "optimizer")
    sync = run_prediction(graph(), replace(p, overlap_grad_reduce=False))
    ops = [r["op"] for r in sync.event_table]
    assert ops.index("dp.wait.bucket.0") < ops.index("dp.all_reduce.launch.bucket.1")


def test_distributed_optimizer_shards_only_real_elements():
    base = TrainingPlan(world_size=2, fsdp_size=2, grad_bucket_elements=100, grad_bucket_alignment=8,
                        master_dtype="fp32", main_grad_dtype="bf16")
    plan = replace(base, **get_baseline("mindspeed", "distributed_optimizer").bind(base))
    ledgers = [compute_static_ledger(graph().manifest, replace(plan, rank=i)) for i in range(2)]
    assert [s.y2_master for s in ledgers] == [64, 56]
    assert [s.y4_grad_buffer for s in ledgers] == [64, 64]
    result = run_prediction(graph(), plan)
    assert any(r["op"] == "optimizer.main_grad.float" and r["alloc_bytes"] == 64 for r in result.event_table)
    alias = run_prediction(graph(), replace(plan, main_grad_dtype="fp32"))
    assert any(r["op"] == "optimizer.main_grad.alias" and r["alloc_bytes"] == 0 for r in alias.event_table)


def test_cli_bucket_policy_and_review_of_explicit_copy(tmp_path):
    (tmp_path / "args.json").write_text(json.dumps({"args": ["--use-mcore-models", "--bf16",
        "--ddp-bucket-size", "8", "--overlap-grad-reduce"]}))
    facts = extract_facts(tmp_path, config="args.json")
    plan = replace(custom("fp32"), world_size=2)
    spec = program(tmp_path, plan, before=[dict(action="allocate", name="fp32", dtype="fp32",
        category="gradient", bytes="weight_bytes * 2")], after=[dict(action="release", name="fp32")])
    res = run_prediction(graph(), plan, framework_spec=spec, facts=facts, evidence_root=tmp_path)
    assert res.plan_summary["grad_bucket_elements"] == 8
    assert res.plan_summary["overlap_grad_reduce"]
    assert any(r["mutation"] == "reuse_main_grad" for r in res.framework_profile["audit"]["release_impact"])
    assert any(r["op"].startswith("allocate.fp32") for r in res.event_table)
