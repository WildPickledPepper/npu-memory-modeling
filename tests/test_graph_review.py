"""Review an unfamiliar symbolic graph before a direct prediction or search."""
from copy import deepcopy
import json

import pytest

from mempred import TrainingPlan, extract_facts, prepare_prediction_context, predict, search_configurations
from mempred.cli import main
from mempred.graph_review import review_graph
from mempred.ir import ModelGraphSpec
from mempred.source_placement import bind_nested_groups


def sample(root):
    (root / "layers.py").write_text("def forward(x):\n    return x.clone()\n")
    facts = extract_facts(root, sources=["layers.py"])
    plan = TrainingPlan(framework_profile="pytorch_2.x_single", sharding_strategy="none")
    graph = dict(dims={"B": 2}, manifest=dict(name="synthetic", notes=["source_sha256="+facts["files"]["layers.py"]],
        parameters=[dict(name="stack.0.proj.weight", shape=[8, 8], module_group="unit")]),
        inputs=[dict(name="x", shape=["B", 8], dtype="bf16")], blocks=[
            dict(name="layer", wrap_unit="unit", inputs=["x"], outputs=["z"], ops=[
                dict(id="projection", op="linear", inputs=["x"], outputs=["y"], params=["stack.0.proj.weight"]),
                dict(id="transform", op="custom_op", inputs=["y"], outputs=["z"],
                     attrs=dict(outputs=[dict(name="z", shape=["B", 8])]))]),
            dict(name="loss", inputs=["z"], outputs=["l"], is_loss_block=True, ops=[
                dict(id="loss", op="square_mean_loss", phase="loss", inputs=["z"], outputs=["l"])])])
    return graph, plan, facts


def test_preseal_review(tmp_path):
    raw, plan, facts = sample(tmp_path)
    ctx = prepare_prediction_context(raw, plan, evidence_root=tmp_path, facts=facts)
    assert predict(ctx)["ranks"][0]["evidence"]["graph_review"]["status"] == "draft"
    todo = review_graph(raw, plan, facts, tmp_path)
    assert list(todo["sites"].values()) == [["transform"]]
    with pytest.raises(ValueError, match="Pending"):
        review_graph(raw, plan, facts, tmp_path, decisions=todo)
    revised = deepcopy(raw)
    node = revised["blocks"][0]["ops"][1]
    node.update(op="clone", attrs={})
    with pytest.raises(ValueError, match="changed"):
        review_graph(revised, plan, facts, tmp_path, decisions=todo)
    sheet = review_graph(revised, plan, facts, tmp_path, draft=raw)
    assert "revision" in sheet["decisions"] and not sheet["sites"]
    for key, answer in sheet["decisions"].items():
        answer.update(status="checked", note="Explicit clone allocates the output.", sources=["layers.py:2"])
    sheet["decisions"]["environment"].update(status="unresolved", note="Missing kernel version")
    sheet["decisions"]["revision"]["sources"] = ["layers.py:9"]
    with pytest.raises(ValueError, match="out of range"):
        review_graph(revised, plan, facts, tmp_path, draft=raw, decisions=sheet)
    sheet["decisions"]["revision"]["sources"] = ["layers.py:2"]
    bound = review_graph(revised, plan, facts, tmp_path, draft=raw, decisions=sheet)
    ctx = prepare_prediction_context(bound, plan, facts=facts, evidence_root=tmp_path)
    out = predict(ctx)
    assert out["ranks"][0]["evidence"]["graph_review"]["status"] == "reviewed_with_gaps"
    assert any("Missing kernel version" in item for item in out["unresolved"])
    alt = predict(ctx, {"micro_batch": 1})
    assert alt["ranks"][0]["evidence"]["graph_review"]["status"] == "recheck_candidate"
    search = search_configurations(ctx, space={"micro_batch": [1, 2]})
    assert any("Missing kernel version" in str(row.get("prediction_pending")) for row in search["history"])
    bound["dims"]["B"] = 4
    with pytest.raises(ValueError, match="changed"):
        prepare_prediction_context(bound, plan, facts=facts, evidence_root=tmp_path)


def test_missing_profile_and_raw_cli_guard(tmp_path):
    raw, plan, _ = sample(tmp_path)
    (tmp_path / "input.json").write_text('{"env_profile":"backend"}')
    facts = extract_facts(tmp_path, config="input.json")
    with pytest.raises(ValueError, match="env-profiles"):
        review_graph(raw, plan, facts, tmp_path)
    graph = tmp_path / "draft.json"
    graph.write_text(json.dumps(raw))
    with pytest.raises(SystemExit):
        main(["search", "--model-graph", str(graph), "--cards", "1",
              "--require-graph-review", "--out", str(tmp_path/"report.json")])
    assert not (tmp_path/"report.json").exists()


def test_nested_registration_uses_parameter_paths_only(tmp_path):
    raw, _, _ = sample(tmp_path)
    raw["manifest"]["parameters"].append(dict(name="stack.0.base", shape=[8], module_group="unit"))
    raw["manifest"]["notes"].append("decoder_forward_sites=example")
    manifest = ModelGraphSpec.from_dict(raw).manifest
    plan = TrainingPlan(framework_profile="pytorch_2.10_fsdp2")
    facts = {"derived": {"execution:lifecycle": {"value": {"patterns": ["stack.{*}", "stack.{*}.proj"]}}}}
    updated = bind_nested_groups(manifest, plan, facts, [])
    assert updated.module_groups() == ["unit.proj", "unit"]
    assert bind_nested_groups(updated, plan, facts, []) == updated
    assert manifest.module_groups() == ["unit"]


def test_registered_but_unexecuted_branch_needs_specific_decision(tmp_path):
    graph, plan, _ = sample(tmp_path)
    graph["manifest"]["parameters"].append(dict(name="aux.1.w", shape=[8], module_group="unused"))
    cfg = dict(fsdp_apply_modules=["stack.{*}.proj", "aux.{*}", "missing"])
    (tmp_path / "entry.json").write_text(json.dumps(cfg))
    facts = extract_facts(tmp_path, config="entry.json", sources=["layers.py"])
    sheet = review_graph(graph, plan, facts, tmp_path)
    missing = {k for k in sheet["checks"] if k.startswith("missing_wrapper/")}
    assert missing == {"missing_wrapper/aux.{*}", "missing_wrapper/missing"}
    for answer in sheet["decisions"].values():
        answer.update(status="checked", note="Reviewed calls", sources=["layers.py:1"])
    with pytest.raises(ValueError, match="missing_wrapper"):
        review_graph(graph, plan, facts, tmp_path, decisions=sheet)
    sheet["decisions"]["missing_wrapper/aux.{*}"].update(status="inactive", note="No call in forward")
    sheet["decisions"]["missing_wrapper/missing"].update(status="unresolved", note="Unknown external hook")
    bound = review_graph(graph, plan, facts, tmp_path, decisions=sheet)
    ctx = prepare_prediction_context(bound, plan, facts=facts, evidence_root=tmp_path)
    assert "Unknown external hook" in str(predict(ctx)["unresolved"])


def test_column_parallel_loss_uses_local_logits_and_token_reductions(tmp_path):
    from mempred.engine import _simulate_events
    raw, _, _ = sample(tmp_path)
    raw["manifest"]["parameters"][0]["tp_axis"] = "col"
    raw["inputs"].append(dict(name="target", shape=["B"], dtype="int64"))
    raw["blocks"][0]["ops"].pop()
    raw["blocks"][0]["outputs"] = ["y"]
    raw["blocks"][1].update(inputs=["y", "target"], ops=[
        dict(id="loss", op="cross_entropy", phase="loss", inputs=["y", "target"], outputs=["l"],
             attrs={"vocab_parallel": True})])
    plan = TrainingPlan(framework_profile="pytorch_2.x_single", sharding_strategy="none", world_size=2, tp_size=2)
    memory, _, _ = _simulate_events(ModelGraphSpec.from_dict(raw), plan, None, {})
    assert {b.shape for b in memory.blocks if b.name == "loss.local_float"} == {(2, 4)}
    assert not any(e.op.startswith("tp.all_gather") for e in memory.events)
    assert sum(e.op.startswith("tp.all_reduce.ce.") for e in memory.events) == 3 * plan.num_steps
    assert sum(e.op == "loss.local_softmax_grad_inplace" for e in memory.events) == plan.num_steps
