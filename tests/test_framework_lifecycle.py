"""Source contracts, registration order and asynchronous lifetimes on synthetic graphs."""
from dataclasses import replace
import json

import pytest

from mempred import (ModelGraphBuilder, TrainingPlan, extract_facts, framework_capabilities, predict,
                     predict_rank, prepare_candidate, prepare_prediction_context, search_configurations)
from mempred.frameworks.execution import Layer, compose
from mempred.source_lifecycle import _retention_contract


PLAN = TrainingPlan(framework_profile="pytorch_2.10_fsdp2", world_size=2, fsdp_size=2, grad_accum_steps=2)


def graph():
    b = ModelGraphBuilder("chain")
    x = b.add_input("x", (2, 16), requires_grad=True)
    for name in ("first", "middle", "last"):
        weight = b.add_param(name + ".weight", name, (16, 16))
        with b.block(name, wrap_unit=name, inputs=(x,)):
            x = b.linear(x, weight, id=name)
    with b.block("loss", is_loss_block=True, inputs=(x,)):
        b.square_mean_loss(x, id="loss")
    return b.build()


def write(root, name, content):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def setup(root, source, **kwargs):
    write(root, "train.py", source)
    facts = extract_facts(root, trainer="train.py", **kwargs)
    return prepare_prediction_context(graph(), PLAN, facts=facts, evidence_root=root)


def test_rule_dependencies_override_and_conflict():
    base = Layer("native@1", (), {"policy": "a"})
    patch = Layer("vendor@2", ("native@1",), {"policy": "b"}, ("policy",))
    compiled = compose([patch, base])
    assert compiled == compose([base, patch])
    assert compiled["owners"]["policy"] == "vendor@2"
    changed = compose([replace(base, evidence=({"sha256": "new"},)), patch])
    assert changed["layers"][1]["sha256"] != compiled["layers"][1]["sha256"]
    for invalid in ([patch], [base, base], [base, replace(patch, replaces=())],
                    [replace(base, requires=(patch.name,)), patch],
                    [base, patch, replace(patch, name="sibling")]):
        with pytest.raises(ValueError):
            compose(invalid)
    for family, catalog in framework_capabilities().items():
        for strategy, detail in catalog["strategies"].items():
            result = detail["execution"]["rule_set"]["rules"]
            assert (result["framework"], result["version"], result["strategy"]) == (
                family, catalog["version"], strategy)


def test_prefetch_already_executed_owner_survives_forward(tmp_path):
    ctx = setup(tmp_path, """def train():
    model.middle.set_modules_to_forward_prefetch([model.first])
    model.last.set_modules_to_backward_prefetch([model.middle])
""", entry="train")
    point = prepare_candidate(ctx)
    result = predict_rank(point)
    events = [r for r in result.event_table if r["step"] == 2 and r["microbatch"] == 1]
    ops = [e["op"] for e in events]
    gather = ops.index("fsdp.prefetch.first")
    assert ops.count("fsdp.prefetch.first") == 1
    wait = ops.index("fsdp.alloc_all_gather_outputs.first", gather)
    assert events[gather]["phase"] == "forward" and events[wait]["phase"] == "backward"
    assert ops.index("fsdp.free_ag_comm.first", gather) == wait + 1
    assert "fsdp.prefetch.middle" in ops
    assert result.event_table[-1]["after_bytes"] == result.static_ledger.resident_steady_bytes
    assert "execution_order_prefetch" in {x["mutation"] for x in result.framework_profile["audit"]["release_impact"]}
    compact = predict(point)
    assert compact["ranks"][0]["evidence"]["execution_rules"]["rules"]["targets"]["forward"] == {
        "middle": ["first"]}
    report = search_configurations(ctx, space={}, prune=False)
    assert report["best"]["rank_peaks_bytes"] == compact["rank_peaks"]
    assert report["history"][0]["source_events"]["0"]["execution_rules"]["sha256"] == (
        point.resolved_config["execution_sha256"])
    other = predict(ctx, dict(framework="deepspeed", sharding_strategy="zero2"))
    assert "execution_rules" not in other["ranks"][0]["evidence"]
    assert predict(ctx, {"fwd_prefetch": 1})["status"] == "unresolved"


def test_hook_scope_dynamic_and_conflicting_bindings(tmp_path):
    ctx = setup(tmp_path, """def unused():
    model.first.set_modules_to_forward_prefetch([model.middle])
def train():
    if False:
        model.first.set_modules_to_forward_prefetch([model.last])
    model.first.set_modules_to_forward_prefetch(dynamic)
""", entry="train")
    result = predict(ctx)
    assert any("Dynamic forward" in s for s in result["unresolved"])
    assert "execution_rules" not in result["ranks"][0]["evidence"]
    conflict = setup(tmp_path, """model.first.set_modules_to_forward_prefetch([model.last])
model.first.set_modules_to_forward_prefetch([model.middle])
""")
    with pytest.raises(ValueError, match="Conflicting forward"):
        prepare_candidate(conflict)


REDUCE = """def post_backward(self):
    if self.comm_ctx.reduce_scatter_state is not None:
        stream.wait_event(self.comm_ctx.reduce_scatter_state.event)
        self.comm_ctx.reduce_scatter_state = None
    self.comm_ctx.reduce_scatter_state = ReduceScatterState(reduce_scatter_input, event)
"""
CALLBACK = """def _root_post_backward_final_callback(self):
    if self._state_ctx.is_last_backward:
        stream.wait_event(self._comm_ctx.reduce_scatter_state.event)
        self._comm_ctx.reduce_scatter_state = None
"""
LOOP = """def train():
    for i in range(grad_accum_steps):
        final = i == grad_accum_steps - 1
        model.set_is_last_backward(final)
        loss.backward()
"""


def native(tmp_path, callback=CALLBACK):
    from textwrap import indent
    write(tmp_path, "_fsdp_state.py", "class FSDPState:\n" + indent(callback, "    "))
    write(tmp_path, "_fsdp_param_group.py", "class FSDPParamGroup:\n" + indent(REDUCE, "    "))
    return setup(tmp_path, LOOP, entry="train", sources=["_fsdp_state.py", "_fsdp_param_group.py"])


def test_native_retains_only_until_next_wait_and_invalidates_cache(tmp_path):
    ctx = native(tmp_path)
    point = prepare_candidate(ctx, rank=0)
    detail = predict_rank(point)
    for step in (1, 2):
        rows = [e for e in detail.event_table if e["step"] == step]
        ops = [r["op"] for r in rows]
        assert ops.count("fsdp.retain_reduce_scatter_state") == 1
        carry = ops.index("fsdp.retain_reduce_scatter_state")
        wait = ops.index("fsdp.async_reduce_complete.last", carry)
        assert rows[carry]["microbatch"] == 1 and rows[wait]["microbatch"] == 2
        assert rows[wait]["free_bytes"] == 16 * 16 * 4
        assert carry < ops.index("fsdp.all_gather.first", carry) < wait < ops.index("fsdp.foreach_reduce.last", wait)
        assert ops.count("fsdp.flush_async_reduce") == 1
    assert detail.event_table[-1]["after_bytes"] == detail.static_ledger.resident_steady_bytes
    predict(point)
    hits = _retention_contract.cache_info().hits
    native(tmp_path)
    assert _retention_contract.cache_info().hits > hits
    changed = native(tmp_path, CALLBACK.replace("self._state_ctx.is_last_backward", "True"))
    with pytest.raises(ValueError, match="changed"):
        predict(point)
    fresh = predict_rank(changed)
    assert all(e["op"] != "fsdp.retain_reduce_scatter_state" for e in fresh.event_table)
    assert any("callback methods" in s for s in fresh.unknown_items)
    assert fresh.event_table == predict_rank(prepare_prediction_context(graph(), PLAN)).event_table
    impacts = {x["mutation"]: x["delta_bytes"] for x in fresh.framework_profile["audit"]["release_impact"]}
    assert impacts["retain_until_next_reduce"] == detail.steady_peak["peak_bytes"] - fresh.steady_peak["peak_bytes"]


def test_backend_and_policy_fingerprints_are_independent():
    def layers(hardware, version):
        plan = replace(PLAN, backend=dict(hardware=hardware, cann=version, dispatch="aclnn"))
        audit = predict_rank(prepare_prediction_context(graph(), plan)).framework_profile["audit"]
        return {x["name"]: x for x in audit["execution_rules"]["layers"]}
    original = layers("910B2", "9.2.0")
    changed = layers("950PR", "9.3.0")
    assert original[PLAN.framework_profile] == changed[PLAN.framework_profile]
    assert original["device_backend"]["sha256"] != changed["device_backend"]["sha256"]
    assert changed["device_backend"]["rules"]["backend"]["arch"] == "regbase"
    assert not layers("unknown", "future")["device_backend"]["rules"]["backend"]["embedding_revisions"]


def test_package_activation_and_version_selection(tmp_path):
    write(tmp_path, "vendor/train.py", "from vendor import utils\n")
    write(tmp_path, "vendor/__init__.py", "from .ops import apply_ops_patch\napply_ops_patch()\n")
    write(tmp_path, "vendor/ops/__init__.py", """from .fully_shard.fully_shard import apply_fully_shard_patch
def apply_ops_patch():
    if envs.get('MM_FSDP_BACKEND') == 'pytorch':
        return
    apply_fully_shard_patch()
""")
    write(tmp_path, "vendor/ops/fully_shard/fully_shard.py", REDUCE + CALLBACK + """
def previous(self):
    pass
def apply_fully_shard_patch():
    FSDPState._root_post_backward_final_callback = _root_post_backward_final_callback
    if '2.7.1' in torch.__version__:
        FSDPParamGroup.post_backward = previous
    elif '2.10.0' in torch.__version__:
        FSDPParamGroup.post_backward = post_backward
    else:
        raise ValueError()
""")

    def run(version, backend):
        write(tmp_path, "config.json", json.dumps(dict(torch_version=version, hardware="910B2",
                                                       env_vars={"MM_FSDP_BACKEND": backend})))
        facts = extract_facts(tmp_path, config="config.json", trainer="vendor/train.py")
        return predict_rank(prepare_prediction_context(graph(), PLAN, facts=facts, evidence_root=tmp_path))

    for version, method in [("2.7.1", "previous"), ("2.10.0+cpu", "post_backward")]:
        rules = run(version, "training").framework_profile["audit"]["execution_rules"]["rules"]
        assert rules["backend"]["hardware"] == "910B2" and rules["fsdp_backend"] == "training"
        assert rules["methods"]["FSDPParamGroup.post_backward"] == method
        assert rules["reduce_input"] == "microbatch_callback"
    assert "methods" not in run("2.10.0", "pytorch").framework_profile["audit"]["execution_rules"]["rules"]
    assert any("ambiguous framework patch" in s for s in run("9.0", "training").unknown_items)
