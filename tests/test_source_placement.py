"""Synthetic storage contracts. All source inputs are read as syntax only."""
from dataclasses import replace
import json

import pytest

from mempred import (ModelGraphBuilder, TrainingPlan, apply_facts, extract_facts, framework_capabilities,
                     predict, predict_rank, prepare_candidate, prepare_prediction_context, search_configurations)
from mempred.cli import main
from mempred.execution_policy import _core_layout
from mempred.source_placement import _root_retention


def graph():
    b = ModelGraphBuilder("small")
    w = b.add_param("model.embed.weight", "embed", (7, 3))
    v = b.add_param("model.layers.0.weight", "inner", (3, 3))
    h = b.add_param("output.weight", "head", (3, 3))
    x = b.add_input("x", (1, 2), dtype="int64")
    with b.block("embed", wrap_unit="embed", inputs=(x,)):
        x = b.embedding(x, w)
    for unit, param in (("inner", v), ("head", h)):
        with b.block(unit, wrap_unit=unit, inputs=(x,)):
            x = b.linear(x, param)
    with b.block("loss", is_loss_block=True, inputs=(x,)):
        b.square_mean_loss(x)
    return b.build()


WRAP = """
def wrap(model, mode):
    from torch.distributed.fsdp import FullyShardedDataParallel as Shard, ShardingStrategy
    if mode in ("full", "grad"):
        strategy = ShardingStrategy.FULL_SHARD if mode == "full" else ShardingStrategy.SHARD_GRAD_OP
        opts = dict(sharding_strategy=strategy, use_orig_params=True)
        for i, layer in enumerate(model.model.layers):
            model.model.layers[i] = Shard(layer, **opts)
        return Shard(model, **opts)
    return model

def main(mode):
    return wrap(model, mode)
"""
ROOT = """
def _post_forward_reshard(state, handle):
    free_unsharded_flat_param = not state._is_root and handle._sharding_strategy in RESHARD_AFTER_FORWARD_HANDLE_STRATEGIES
    _reshard(state, handle, free_unsharded_flat_param)
"""
FLAT = """
def _get_aligned_numel(unsharded_dtype):
    ALIGNMENT = 16
    unsharded_dtype_size = _get_dtype_size(unsharded_dtype)
    aligned_numel = ALIGNMENT // unsharded_dtype_size
    return aligned_numel
class FlatParamHandle:
    def __init__(self, use_orig_params):
        align_addresses = use_orig_params
        self._aligned_numel = _get_aligned_numel(self.dtype) if align_addresses else 0
"""


def source(root, files, **cfg):
    for name, text in files.items():
        (root / name).write_text(text, encoding="utf-8")
    (root / "config.json").write_text(json.dumps({"world_size": 4, "fsdp_size": 4, **cfg}))
    return extract_facts(root, config="config.json", trainer="trainer.py" if "trainer.py" in files else None,
                         sources=[name for name in files if name != "trainer.py"])


@pytest.mark.parametrize("kwargs,reshard", [("", False), (", **opts", True),
                                            (", reshard_after_forward=False", False)])
def test_tied_parent_policy_is_independent_of_children(tmp_path, kwargs, reshard):
    code = f"""
from torch.distributed.fsdp import fully_shard
def main(model):
    opts = dict(reshard_after_forward=True)
    groups = list(model.layers)
    if not model.config.tie_word_embeddings:
        groups.extend([model.table, model.output])
    for group in groups:
        fully_shard(group, **opts)
    fully_shard(model{kwargs})
"""
    facts = source(tmp_path, {"trainer.py": code})
    b = ModelGraphBuilder("tied")
    w = b.add_param("table.weight", "edge", (32, 8))
    v = b.add_param("output.weight", "edge", (32, 8), tied_to=w)
    ids = b.add_input("ids", (1, 4), dtype="int64")
    with b.block("lookup", inputs=(ids,), wrap_unit="edge"):
        x = b.embedding(ids, w)
    with b.block("head", inputs=(x,), wrap_unit="edge"):
        y = b.linear(x, v)
    with b.block("loss", inputs=(y,), is_loss_block=True):
        b.square_mean_loss(y)
    plan = dict(framework_profile="pytorch_2.10_fsdp2")
    ctx = prepare_prediction_context(b.build(), plan, facts=facts, evidence_root=tmp_path)
    point = prepare_candidate(ctx, rank=0)
    assert point.plan.fsdp_root_unit == "edge"
    assert point.plan.fsdp_root_reshard_after_forward is reshard
    assert point.plan.reshard_after_forward
    plain = prepare_prediction_context(graph(), plan, facts=facts, evidence_root=tmp_path)
    assert prepare_candidate(plain, rank=0).plan.fsdp_root_unit is None
    inactive = source(tmp_path, {"trainer.py": code.replace("def main", "def unused")})
    assert "placement:fsdp2_root" not in inactive["derived"]


@pytest.mark.parametrize("mode,reshard", [("full", True), ("grad", False)])
def test_source_flat_handles_and_cli_static(tmp_path, mode, reshard):
    files = {"trainer.py": WRAP, "_runtime_utils.py": ROOT, "_flat_param.py": FLAT}
    facts = source(tmp_path, files, mode=mode, torch_version="2.10.0+cpu")
    ctx = prepare_prediction_context(graph(), {"sharding_strategy": "zero2"}, facts=facts, evidence_root=tmp_path)
    point = prepare_candidate(ctx)
    assert point.plan.framework_profile == "pytorch_2.10_fsdp1"
    assert point.plan.reshard_after_forward == reshard and point.plan.fsdp_root_unit == "root"
    assert point.plan.fsdp_flat_alignment == 8
    assert {p.module_group for p in point.graph.manifest.parameters} == {"model.layers.0", "root"}
    summaries = predict(point)
    ledgers = []
    for rank in range(4):
        result = predict_rank(point, rank=rank)
        assert result.framework_profile["audit"]["execution_rules"]["rules"]["runtime"] == "FSDP1Runtime"
        ledgers.append(result.static_ledger)
        assert summaries["rank_peaks"][rank] == max(e["peak_bytes"] for e in result.event_table)
        root = next(x for x in result.static_ledger.storage_layouts if x["name"] == "root")
        assert [s["start"] for s in root["spans"]] == [0, 24]
        assert root["padded_elements"] == 36
        assert all(e["op"] != "fsdp.reshard.root" for e in result.event_table if e["phase"] == "forward")
        assert any(e["op"] == "fsdp.reshard.model.layers.0" and e["phase"] == "forward"
                   for e in result.event_table) == reshard
    assert sum(r.y3_optimizer for r in ledgers) == (21 + 9 + 9) * 4
    assert sum(r.y7_padding_meta for r in ledgers) == (36 + 12 - 39) * 2
    graph().to_json(tmp_path / "graph.json")
    (tmp_path / "plan.json").write_text("{}")
    (tmp_path / "facts.json").write_text(json.dumps(facts))
    assert main(["static", "--model-graph", str(tmp_path / "graph.json"), "--plan", str(tmp_path / "plan.json"),
                 "--facts", str(tmp_path / "facts.json"), "--out", str(tmp_path / "static.json")]) == 0
    assert json.loads((tmp_path / "static.json").read_bytes())["storage_layouts"] == ledgers[0].to_dict()["storage_layouts"]
    candidate = prepare_candidate(ctx, {"sharding_strategy": "fsdp1", "reshard_after_forward": not reshard})
    assert candidate.plan.reshard_after_forward != reshard
    switched = prepare_candidate(ctx, {"sharding_strategy": "zero2"})
    assert switched.plan.fsdp_flat_alignment is None and switched.plan.fsdp_root_unit is None
    assert switched.graph.manifest == graph().manifest


def test_inactive_wrapper_version_and_function_change(tmp_path):
    files = {"trainer.py": WRAP, "_runtime_utils.py": ROOT, "_flat_param.py": FLAT}
    for mode, version in [("other", "2.10.0"), ("grad", "2.5.0")]:
        facts = source(tmp_path, files, mode=mode, torch_version=version)
        assert "framework_profile" not in apply_facts({}, facts)
    files["trainer.py"] = WRAP.replace("return wrap(model, mode)", "if False:\n        return wrap(model, mode)")
    facts = source(tmp_path, files, mode="full", torch_version="2.10.0")
    assert "placement:fsdp1" not in facts["derived"]
    files["trainer.py"] = WRAP
    hits = _root_retention.cache_info().hits
    facts = source(tmp_path, files, mode="full", torch_version="2.10.0")
    ctx = prepare_prediction_context(graph(), {}, facts=facts, evidence_root=tmp_path)
    assert _root_retention.cache_info().hits > hits
    files["_runtime_utils.py"] = ROOT.replace("not state._is_root and ", "")
    updated = source(tmp_path, files, mode="full", torch_version="2.10.0")
    assert "framework_profile" not in apply_facts({}, updated)
    with pytest.raises(ValueError, match="changed"):
        predict(ctx)


ZERO12 = """
class DeepSpeedZeroOptimizer:
    def setup_buckets(self):
        if self.contiguous_gradients:
            for _, bucket in self.ipg_buckets.items():
                a = torch.empty(int(self.reduce_bucket_size), dtype=self._gradient_reduction_buffer_dtype())
                bucket.buffer.append(a)
            if self.overlap_comm:
                for _, bucket in self.ipg_buckets.items():
                    b = torch.empty(int(self.reduce_bucket_size), dtype=self._gradient_reduction_buffer_dtype())
                    bucket.buffer.append(b)
    def process_gradients(self):
        self.setup_buckets()
    def independent_gradient_partition_epilogue(self):
        self._release_ipg_buffers()
    def _release_ipg_buffers(self):
        for bucket in self.ipg_buckets.values():
            bucket.buffer.clear()
    def _gradient_reduction_buffer_dtype(self):
        return self.gradient_accumulation_dtype if self.use_grad_accum_attribute else self.dtype
"""
ZERO3 = """
class DeepSpeedZeroOptimizer_Stage3:
    def __init__(self):
        self._setup_for_real_optimizer()
    def _setup_for_real_optimizer(self):
        if self.contiguous_gradients:
            for dtype, bucket in self.ipg_buckets.items():
                width = self.reduce_bucket_size
                bucket.buffer = torch.empty(width, dtype=dtype)
"""


def zero(root, stage, enabled=True, overlap=False):
    files = {"stage_1_and_2.py": ZERO12, "stage3.py": ZERO3,
             "config.py": "class DeepSpeedZeroConfig:\n    contiguous_gradients: bool = True\n"}
    config = dict(stage=stage, overlap_comm=overlap, reduce_bucket_size=16)
    if not enabled:
        config["contiguous_gradients"] = False
    facts = source(root, files, zero_optimization=config, deepspeed_version="0.20.3", reduce_dtype="bf16")
    return prepare_prediction_context(graph(), {}, facts=facts, evidence_root=root)


@pytest.mark.parametrize("stage", [1, 2, 3])
@pytest.mark.parametrize("overlap", [False, True])
def test_zero_bucket_lifetime_and_export(tmp_path, stage, overlap):
    ctx = zero(tmp_path, stage, overlap=overlap)
    point = prepare_candidate(ctx)
    result = predict_rank(point)
    rules = result.framework_profile["audit"]["execution_rules"]["rules"]
    assert rules["runtime"] == "ZeroRuntime" and rules["zero_bucket"]["version"] == "0.20.3"
    assert result.static_ledger.y6_other_buffer == (32 if stage == 3 else 0)
    for step in (1, 2):
        events = [r for r in result.event_table if r["step"] == step]
        ops = [e["op"] for e in events]
        if stage < 3:
            assert ops.count("zero.setup_buckets") == ops.count("zero.release_ipg_buffers") == 1
            assert events[ops.index("zero.setup_buckets")]["alloc_bytes"] == (64 if overlap else 32)
            assert ops.index("zero.release_ipg_buffers") < next(i for i, r in enumerate(events) if r["phase"] == "optimizer")
            if stage == 2:
                local = result.static_ledger.group_bytes["embed"]["gradient_capacity"]
                assert events[ops.index("zero.reduce_scatter.embed")]["alloc_bytes"] == local < 42
        else:
            assert "zero.setup_buckets" not in ops
    exported = prepare_prediction_context(point.graph, point.plan)
    assert predict_rank(exported).event_table == result.event_table
    assert framework_capabilities("deepspeed", f"zero{stage}", version="0.20.3")["version"] == "0.20.3"
    report = search_configurations(ctx, space={"sharding_strategy": [f"zero{stage}"]})
    assert report["framework_versions"]["deepspeed"] == "0.20.3"
    assert report["best"]["peak_bytes"] == predict(point)["peak_bytes"]
    inactive = predict_rank(zero(tmp_path, stage, enabled=False))
    assert inactive.static_ledger.y6_other_buffer == 0
    assert all(e["op"] != "zero.setup_buckets" for e in inactive.event_table)


def test_zero_duplicate_bucket_and_conflicting_version(tmp_path):
    ctx = zero(tmp_path, 3)
    plan = prepare_candidate(ctx).plan
    repeated = prepare_prediction_context(graph(), plan, facts=ctx.facts, evidence_root=tmp_path)
    assert predict_rank(repeated).static_ledger.y6_other_buffer == 32
    wrong = replace(plan.runtime_spec, version="0.19.9")
    mismatch = prepare_prediction_context(graph(), replace(plan, runtime_spec=wrong), facts=ctx.facts,
                                          evidence_root=tmp_path)
    assert predict(mismatch)["status"] == "unresolved"


def test_core_cache_and_layout_rules(tmp_path):
    plan = TrainingPlan(framework_profile="custom:core", sharding_strategy="ddp", world_size=4,
                        runtime_spec={"framework": "Megatron Core", "version": "0.12.1",
                                      "persistent_grad_buffer": True})
    def run(*extra):
        facts = source(tmp_path, {}, fsdp_size=1, args=["--use-mcore-models", "--bf16", "--overlap-grad-reduce",
                                         "--ddp-bucket-size=12", *extra])
        return predict_rank(prepare_prediction_context(graph(), plan, facts=facts, evidence_root=tmp_path))
    first = run()
    hits = _core_layout.cache_info().hits
    repeated = run("--irrelevant")
    assert repeated.event_table == first.event_table and _core_layout.cache_info().hits > hits
    changed = run("--grad-reduce-in-bf16")
    assert first.static_ledger.y4_grad_buffer == 2 * changed.static_ledger.y4_grad_buffer
    layout = changed.framework_profile["audit"]["execution_rules"]["rules"]["gradient_layout"]
    assert layout["main_grad_dtype"] == "bf16" and layout["grad_bucket_elements"] == 12
    with pytest.raises(ValueError, match="precision"):
        run("--main-grads-dtype", "fp32", "--grad-reduce-in-bf16")


@pytest.mark.parametrize("family", ["megatron_core", "mindspeed"])
@pytest.mark.parametrize("strategy,collective", [("ddp", "all_reduce"), ("distributed_optimizer", "reduce_scatter")])
def test_core_schedule_wait_and_alias(family, strategy, collective):
    ctx = prepare_prediction_context(graph(), training_requirements=dict(
        world_size=4, framework=family, sharding_strategy=strategy, master_dtype="fp32",
        grad_accum_steps=2, grad_sync_mode="last_microbatch"))
    result = predict_rank(ctx)
    rules = result.framework_profile["audit"]["execution_rules"]["rules"]
    assert rules["runtime"] == "CoreRuntime"
    rows = [r for r in result.event_table if r["step"] == 2]
    names = [r["op"] for r in rows]
    assert not any(op.startswith("fsdp.") for op in names)
    assert names.count("core.accumulate_main_grad.head") == 2
    launch = f"dp.{collective}.launch.main_grad.0"
    assert rows[names.index(launch)]["microbatch"] == 2
    assert names.index(launch) < names.index("dp.wait.main_grad.0") < names.index("optimizer.main_grad.alias")
    assert rows[-1]["after_bytes"] == result.static_ledger.resident_steady_bytes


def test_workspace_threshold_recomputed_across_ranks():
    ctx = prepare_prediction_context(graph(), dict(framework_profile="pytorch_2.10_fsdp2",
                                                   world_size=4, fsdp_size=4))
    summary = predict(ctx)
    site = summary["nearest_workspace"]
    assert site["additional_bytes_to_exceed"] >= 1
    assert site["event_peak_bytes"] + site["additional_bytes_to_exceed"] == summary["peak_bytes"] + 1
    assert site["additional_bytes_to_exceed"] == min(
        summary["peak_bytes"] - row["nearest_workspace"]["event_peak_bytes"] + 1 for row in summary["ranks"])
    assert search_configurations(ctx, space={})["best"]["nearest_workspace"] == site
