"""Execution-policy regressions use synthetic evidence only."""
from dataclasses import replace
import json

import pytest

from mempred import ModelGraphBuilder, TrainingPlan, run_prediction
from mempred.execution_policy import resolve_execution
from mempred.facts import extract_facts
from mempred.framework_spec import FrameworkSpec, PHASES, _digest


def graph(*, expert=False, shared=False):
    b = ModelGraphBuilder("policy")
    b.add_param("table", "embed", (128, 16))
    b.add_param("weight", "inner", (16, 16), is_expert=expert)
    ids = b.add_input("ids", (1, 8), dtype="int64")
    with b.block("embed", wrap_unit="embed", inputs=(ids,)):
        y = b.embedding(ids, "table", id="lookup")
    with b.block("inner", wrap_unit="inner", inputs=(y,)):
        z = b.linear(y, "weight", id="project")
    if shared:
        with b.block("head", wrap_unit="embed", inputs=(z,)):
            z = b.linear(z, "table", id="tied")
    with b.block("loss", inputs=(z,), is_loss_block=True):
        b.square_mean_loss(z)
    return b.build()


@pytest.mark.parametrize("backend,assumed", [
    ({}, True), ({"cann": "9.3.0"}, True), ({"dispatch": "aclnn"}, True),
    ({"cann": "9.4.0"}, False), ({"dispatch": "acl_op"}, False),
    ({"torch_npu": "2.100.0"}, False), ({"hardware": "unknown"}, False),
])
def test_partial_backend(backend, assumed):
    plan = TrainingPlan(framework_profile="pytorch_2.x_single", sharding_strategy="none", backend=dict({"hardware": "910B4", "torch_npu": "2.10.0.post7"}, **backend))
    result = run_prediction(graph(), plan)
    audit = result.framework_profile["audit"]
    site = next(s for s in audit["peak_impact"] if s["name"].endswith(".embedding_backward"))
    assert site["bytes"] == (8192 if assumed else 0)
    assert site["alternative_bytes"] == (0 if assumed else 8192)
    assert site["signature"]["dispatch"] == backend.get("dispatch")
    assert site["signature"]["cann"] == backend.get("cann")
    assert any("Assumed ACLNN" in note for note in audit["assumptions"]) == assumed


def test_declared_accumulator_beats_guess():
    g = graph()
    g.blocks[0].ops[0].attrs["backward_accum_dtype"] = "none"
    p = TrainingPlan(framework_profile="pytorch_2.x_single", sharding_strategy="none", backend=dict(hardware="910B2", torch_npu="2.10.0"))
    audit = run_prediction(g, p).framework_profile["audit"]
    assert not any("Assumed ACLNN" in note for note in audit["assumptions"])


@pytest.mark.parametrize("stage", [1, 2])
def test_zero_partitions_are_consumed_at_step(stage):
    plan = TrainingPlan(framework_profile=f"deepspeed_zero{stage}", sharding_strategy=f"zero{stage}",
                        world_size=4, fsdp_size=4, zero_grad_set_to_none=False, optimizer="adamw_single",
                        master_dtype="fp32", moment_dtype="fp32")
    result = run_prediction(graph(), plan)
    assert result.static_ledger.y4_grad_buffer == 0
    assert not result.plan_summary["zero_grad_set_to_none"]
    assert result.event_table[-1]["after_bytes"] == result.static_ledger.resident_steady_bytes
    assert replace(plan, runtime_spec={"persistent_grad_buffer": True}).effective_persistent_grad_buffer
    assert TrainingPlan(zero_grad_set_to_none=False).effective_persistent_grad_buffer


@pytest.mark.parametrize("args,width", [([], 4), (["--grad-reduce-in-bf16"], 2),
                                         (["--main-grads-dtype=bf16"], 2)])
def test_main_grad_is_not_the_autograd_output(tmp_path, args, width):
    (tmp_path / "config.json").write_text(json.dumps({"args": ["--bf16", "--use-mcore-models", *args]}))
    facts = extract_facts(tmp_path, config="config.json")
    p = TrainingPlan(framework_profile="custom:core", sharding_strategy="ddp",
                     runtime_spec={"framework": "Megatron", "version": "0.12.1", "persistent_grad_buffer": True})
    rules = {phase: [] for phase in PHASES}
    for phase in ("pre_forward", "pre_backward"):
        rules[phase] = [dict(action="bind", name="resident")]
    rules["post_backward"] = [dict(action="publish", name="full_grad")]
    rules["before_optimizer"] = [dict(action="alias", name="master", source="main_grad")]
    rules["after_optimizer"] = [dict(action="release", name="master")]
    spec = FrameworkSpec(dict(schema_version="mempred-framework-v1", framework="Megatron", version="0.12.1",
                              plan_sha256=_digest(p.to_dict()), files={}, rules=rules,
                              evidence={k: dict(status="assumed", note="test") for k in
                                        ("placement", "schedule", "offload", "optimizer", *rules)}), tmp_path)
    result = run_prediction(graph(), p, facts=facts, evidence_root=tmp_path, framework_spec=spec)
    assert result.static_ledger.y4_grad_buffer == (128 + 16) * 16 * width
    assert result.plan_summary["grad_dtype"] == "bf16"
    assert result.event_table[-1]["after_bytes"] == result.static_ledger.resident_steady_bytes


def test_expert_policy_scope_and_conflict(tmp_path):
    file = "expert_fully_shard_parallel.py"
    (tmp_path / file).write_text("""def expert_fully_shard_modules():
    config = {'mp_policy': MixedPrecisionPolicy(reduce_dtype=torch.float32)}
    fully_shard_fn(expert, **config)
""")
    facts = extract_facts(tmp_path, sources=[file])
    p = TrainingPlan(framework_profile="custom:ep", runtime_spec={"framework": "FSDPTurbo"},
                     world_size=2, ep_size=2, reduce_dtype="bf16")
    manifest = graph(expert=True).manifest
    resolved = resolve_execution(p, manifest, facts, tmp_path, [])
    assert resolved.reduction_dtype("embed") == "bf16"
    assert resolved.reduction_dtype("inner") == "fp32"
    assert resolve_execution(replace(p, ep_size=1), manifest, facts, tmp_path, []) == replace(p, ep_size=1)
    with pytest.raises(ValueError, match="conflicts"):
        resolve_execution(replace(p, unit_reduce_dtypes={"inner": "bf16"}), manifest, facts, tmp_path, [])


def test_fsdp1_root_and_flat_cast():
    p = TrainingPlan(framework_profile="pytorch_2.10_fsdp1", sharding_strategy="fsdp1",
                     world_size=4, fsdp_size=4, fsdp_root_unit="embed")
    for reshard in (False, True):
        r = run_prediction(graph(shared=True), replace(p, reshard_after_forward=reshard))
        rows = [row for row in r.event_table if row["step"] == 2]
        assert not any("alloc_all_gather_outputs" in row["op"] for row in rows)
        assert not any(row["op"] == "fsdp.reshard.embed" and row["phase"] == "forward" for row in rows)
        assert any(row["op"] == "fsdp.reshard.inner" and row["phase"] == "forward" for row in rows) == reshard
        assert next(row["alloc_bytes"] for row in rows if row["op"] == "fsdp1.cast_flat_grad.embed") == 8192
        assert rows[-1]["after_bytes"] == r.static_ledger.resident_steady_bytes


@pytest.mark.parametrize("root_reshard", [True, False, None])
def test_parent_hooks_span_all_children_and_exclude_external_loss(root_reshard):
    p = TrainingPlan(framework_profile="pytorch_2.10_fsdp2", world_size=4, fsdp_size=4,
                     fsdp_root_unit="embed", fsdp_root_reshard_after_forward=root_reshard,
                     reshard_after_forward=True, grad_accum_steps=2)
    r = run_prediction(graph(shared=True), p)
    for micro in (1, 2):
        events = [e for e in r.event_table if e["step"] == 2 and e["microbatch"] == micro]
        ops = [e["op"] for e in events]
        assert ops.count("fsdp.all_gather.embed") == (2 if root_reshard else 1)
        assert "fsdp.prefetch.embed" not in ops
        assert ops.index("fsdp.all_gather.embed") < ops.index("lookup") < ops.index("project") < ops.index("tied")
        assert ops.index("project") < ops.index("fsdp.reshard.inner") < ops.index("tied")
        assert ops.index("fsdp.free_ag_comm.embed") < ops.index("project")
        if root_reshard:
            assert ops.index("tied") < ops.index("fsdp.reshard.embed") < ops.index("tied.backward")
        else:
            assert "fsdp.reshard.embed" not in ops
        assert ops.index("tied.backward") < ops.index("lookup.backward") < ops.index("fsdp.reshard_bwd.embed")
        assert ops.count("fsdp.reduce_scatter.embed") == 1
    assert r.event_table[-1]["after_bytes"] == r.static_ledger.resident_steady_bytes


def test_noreshard_shared_storage_survives_until_last_backward():
    p = TrainingPlan(framework_profile="pytorch_2.10_fsdp2", world_size=4, fsdp_size=4,
                     reshard_after_forward=False)
    rows = run_prediction(graph(shared=True), p).event_table
    assert sum(row["op"] == "fsdp.all_gather.embed" for row in rows) == p.num_steps
    assert not any(row["op"] == "fsdp.prefetch.embed" for row in rows)


def test_ddp_view_and_workload_review(tmp_path):
    (tmp_path / "train.py").write_text("model = DDP(model, gradient_as_bucket_view=False)")
    (tmp_path / "args.json").write_text("{}")
    (tmp_path / "index.json").write_text(json.dumps([dict(id=3, resolved_config_path="args.json",
                                                          train_script_path="train.py", grad_accum_steps=2)]))
    facts = extract_facts(tmp_path, case_index="index.json", case_id=3)
    p = TrainingPlan(framework_profile="pytorch_2.x_ddp", world_size=4, sharding_strategy="ddp")
    result = run_prediction(graph(), p, facts=facts, evidence_root=tmp_path)
    assert any("copy_to_bucket" in row["op"] for row in result.event_table)
    assert not result.framework_profile["audit"]["comparison_inputs"]["indexed_workload_consistent"]
    view = run_prediction(graph(), replace(p, gradient_as_bucket_view=True))
    assert not any("copy_to_bucket" in row["op"] for row in view.event_table)


def test_scoped_reduction_changes_only_selected_unit():
    plan = TrainingPlan(framework_profile="pytorch_2.10_fsdp2", world_size=4, fsdp_size=4,
                        reduce_dtype="bf16", unit_reduce_dtypes={"inner": "fp32"})
    result = run_prediction(graph(), plan)
    alloc = {row["op"]: row["alloc_bytes"] for row in result.event_table}
    assert alloc["fsdp.foreach_reduce.inner"] == 16 * 16 * 4
    assert alloc["fsdp.reduce_scatter.inner"] == 16 * 16
    assert alloc["fsdp.foreach_reduce.embed"] == 128 * 16 * 2
    with pytest.raises(ValueError, match="Unknown reduction units"):
        run_prediction(graph(), replace(plan, unit_reduce_dtypes={"typo": "fp32"}))


def test_indexed_config_without_index_is_visible(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"case_id": "batch", "world_size": 1}))
    facts = extract_facts(tmp_path, config="config.json")
    plan = TrainingPlan(framework_profile="pytorch_2.x_single", sharding_strategy="none")
    result = run_prediction(graph(), plan, facts=facts, evidence_root=tmp_path)
    audit = result.framework_profile["audit"]
    assert not audit["comparison_inputs"]["indexed_workload_consistent"]
    assert any("--case-index" in issue for issue in audit["warnings"])
