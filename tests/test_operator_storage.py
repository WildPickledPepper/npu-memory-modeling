from dataclasses import replace
from hashlib import sha256
import json

from mempred import ModelGraphSpec, TrainingPlan, extract_facts, run_prediction
from mempred.source_storage import _delta_tensors, _linear_grouped_grad
import ast


def test_delta_scan_pads_sequence_and_counts_shared_state_once():
    cfg = dict(linear_num_value_heads=3, linear_key_head_dim=4, linear_value_head_dim=8)
    saved = _delta_tensors(2, 17, cfg, 8)
    tensors = {key: shape for key, shape, dtype in saved if dtype == "fp32"}
    assert len(tensors) == len(saved)
    assert tensors["query"] == [2, 3, 3, 8, 4]
    assert tensors["v_new"] == [2, 3, 3, 8, 8]
    assert tensors["state_inputs"] == [2, 3, 3, 4, 8]
    assert tensors["ut_system"] == [2, 3, 3, 8, 8]
    assert _delta_tensors(2, 17, {}, 8) == []


def test_transposed_grouped_grad_requires_separate_live_copy():
    from mempred.engine import _simulate_events
    model = ast.parse("grouped_matmul(tokens, counts, self.experts)")
    source = """def backward(ctx, grad):
    if ctx.weights_layout == 'linear':
        grad_weight = grad_weight.transpose(1, 2)
    return grad, grad_weight, None
"""
    assert _linear_grouped_grad(model, ast.parse(source)) == {"experts"}
    assert not _linear_grouped_grad(model, ast.parse(source.replace("return grad, grad_weight,",
                                                                   "return grad, grad_weight.contiguous(),")))
    graph = ModelGraphSpec.from_dict(dict(
        manifest=dict(name="toy", parameters=[dict(name="m.experts", shape=[2, 8, 4], module_group="m")]),
        inputs=[dict(name="x", shape=[16, 4], requires_grad=True)],
        blocks=[dict(name="m", inputs=["x"], outputs=["z"], wrap_unit="m",
                     ops=[dict(id="mm", op="grouped_matmul", inputs=["x"], outputs=["z"],
                               params=["m.experts"], attrs=dict(copy_transposed_grad=True, out_dim=8))]),
                dict(name="loss", inputs=["z"], outputs=["loss"], is_loss_block=True,
                     ops=[dict(id="loss", op="square_mean_loss", inputs=["z"], outputs=["loss"])])]))
    plan = TrainingPlan(framework_profile="pytorch_2.x_single", sharding_strategy="none")
    memory, _, sweep = _simulate_events(graph, plan, None, {})
    event = next(e for e in memory.events if e.op == "mm.accumulate_grad.contiguous")
    original, copy = memory.blocks[event.reads[0]], memory.blocks[event.writes[0]]
    assert original.last_event == copy.born_event < copy.last_event
    assert original.nbytes == copy.nbytes == 2 * 8 * 4 * 2
    assert sweep.rows[copy.born_event]["by_category_bytes"]["full_grad"] == 2 * copy.nbytes


def test_eager_storage_lifetime_and_explicit_override(tmp_path):
    src = tmp_path / "operator.py"
    src.write_text("""class Normalize:
    def forward(self, x):
        output = self._norm(x.float())
        return output.type_as(x)
class Mix:
    def forward(self, x):
        h = self.hc_norm(x)
        return torch.sigmoid(self.input_mix_weight_up(self.input_mix_weight_down(h))) * h
""")
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(dict(qhc_implementation="eager")))
    keys = ("hc_norm", "input_mix_weight_up", "input_mix_weight_down")
    params = [dict(name=f"m.{key}.weight", shape=[4] if key == "hc_norm" else [4, 4],
                   module_group="m") for key in keys]
    graph = ModelGraphSpec.from_dict(dict(
        manifest=dict(name="toy", parameters=params, notes=["source_sha256=" + sha256(src.read_bytes()).hexdigest()]),
        dims=dict(B=2, S=3), inputs=[dict(name="x", shape=[2, 3, 4], requires_grad=True)],
        blocks=[dict(name="m", inputs=["x"], outputs=["z"], checkpoint=True, wrap_unit="m",
                     ops=[dict(id="mix", op="custom_op", inputs=["x"], outputs=["z"],
                               params=[p["name"] for p in params],
                               attrs=dict(save_inputs=["x"], outputs=[dict(name="z", shape=[2, 3, 4])]))]),
                dict(name="loss", inputs=["z"], outputs=["loss"], is_loss_block=True,
                     ops=[dict(id="loss", op="square_mean_loss", inputs=["z"], outputs=["loss"])])]))
    plan = TrainingPlan(framework_profile="pytorch_2.x_single", sharding_strategy="none")

    def run(plan):
        facts = extract_facts(tmp_path, config="config.json", sources=["operator.py"])
        return run_prediction(graph, plan, facts=facts, evidence_root=tmp_path, sensitivity=False)

    result = run(plan)
    assert result.framework_profile["audit"]["operator_storage"]["sites"] == {"mix": 4}
    rows = {r["op"]: r for r in result.event_table if r["step"] == 2}
    saved = 2 * 3 * 4 * (4 + 4 + 2 + 2)
    assert rows["mix"]["free_bytes"] >= saved
    assert rows["recompute.mix"]["alloc_bytes"] >= saved
    assert rows["mix.backward"]["free_bytes"] >= saved
    assert len(graph.blocks[0].ops[0].attrs["outputs"]) == 1
    assert "operator_storage" not in run(replace(plan, inference_only=True)).framework_profile["audit"]
    cfg.write_text(json.dumps(dict(qhc_implementation="fused")))
    assert "operator_storage" not in run(plan).framework_profile["audit"]
