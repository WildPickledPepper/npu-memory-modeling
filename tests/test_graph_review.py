"""Review an unfamiliar symbolic graph before a direct prediction or search."""
from copy import deepcopy
from dataclasses import replace
import json

import pytest

from mempred import TrainingPlan, extract_facts, prepare_prediction_context, predict, search_configurations
from mempred.cli import main
from mempred.graph_review import review_graph
from mempred.graph_patch import patch_graph
from mempred.framework_spec import _digest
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
    assert search["best"]["micro_batch"] == 2 and search["review_required"] == 1
    assert search["best"]["review_status"] == {"0": "reviewed_with_gaps"}
    assert search["history"][search["review_required_ids"][0]]["micro_batch"] == 1
    assert not search["complete"] and search["stop_reason"] == "review_required"
    bound["dims"]["B"] = 4
    with pytest.raises(ValueError, match="changed"):
        prepare_prediction_context(bound, plan, facts=facts, evidence_root=tmp_path)


def test_missing_profile_and_raw_cli_guard(tmp_path):
    raw, plan, _ = sample(tmp_path)
    (tmp_path / "input.json").write_text('{"env_profile":"backend"}')
    facts = extract_facts(tmp_path, config="input.json", sources=["layers.py"])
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


def _fill(sheet):
    for answer in sheet["decisions"].values():
        answer.update(status="checked", note="Verified tensor flow in the implementation", sources=["layers.py:2"])
    return sheet


def test_patch_keeps_symbolic_shapes_and_detects_bad_targets(tmp_path):
    raw, plan, facts = sample(tmp_path)
    original = deepcopy(raw)
    patch = dict(graph_sha256=_digest(raw), edits=[dict(op_id="transform", expect_op="custom_op",
                 attrs=dict(save_outputs=["z"], backward_temps=[dict(name="scratch", shape=["B", 8])]))])
    revised = patch_graph(raw, patch)
    assert raw == original
    assert revised["blocks"][0]["ops"][1]["attrs"]["backward_temps"][0]["shape"][0] == "B"
    sheet = review_graph(revised, plan, facts, tmp_path, draft=raw)
    assert sheet["changes"]["nodes"]["changed"] == ["transform"]
    with pytest.raises(ValueError, match="graph_sha256"):
        patch_graph(revised, patch)
    with pytest.raises(ValueError, match="matches"):
        patch_graph(raw, dict(patch, edits=[dict(patch["edits"][0], count=2)]))
    with pytest.raises(ValueError, match="unavailable"):
        patch_graph(raw, dict(patch, edits=[dict(move_block="loss", before="layer")]))
    raw["blocks"][0]["ops"][1]["inputs"] = ["misspelled"]
    with pytest.raises(ValueError, match="misspelled"):
        review_graph(raw, plan, facts, tmp_path)
    with pytest.raises(ValueError, match="misspelled"):
        predict(prepare_prediction_context(raw, plan))


def test_one_patch_for_repeated_nodes(tmp_path):
    raw, _, _ = sample(tmp_path)
    raw["blocks"] = [dict(name="layer.{i}", repeat={"count": 3, "first_replace": {"h.-1": "x"}},
        inputs=["h.{i-1}"], outputs=["h.{i}"], ops=[
            dict(id="op.{i}", op="clone", inputs=["h.{i-1}"], outputs=["h.{i}"])])]
    patch = dict(graph_sha256=_digest(raw), edits=[dict(op_id="op.{i}", count=3, expect_op="clone",
        replace=[dict(id="op.{i}", op="silu", inputs=["x"], outputs=["h.{i}"])])])
    for key, value in (("source", raw), ("patch", patch)):
        (tmp_path/key).write_text(json.dumps(value))
    assert main(["patch-graph", "--model-graph", str(tmp_path/"source"), "--patch", str(tmp_path/"patch"),
                 "--out", str(tmp_path/"out")]) == 0
    blocks = json.loads((tmp_path/"out").read_bytes())["blocks"]
    assert [b["ops"][0]["outputs"][0] for b in blocks] == ["h.0", "h.1", "h.2"]
    assert raw["blocks"][0]["ops"][0]["op"] == "clone"


def test_order_conflict_and_patch(tmp_path):
    raw, plan, _ = sample(tmp_path)
    (tmp_path/"layers.py").write_text('''class Branch:
    def aux(self, x):
        return self.right(x)
    def forward(self, x):
        a = self.left(x)
        b = self.aux(x)
        return a+b
''')
    facts = extract_facts(tmp_path, sources=["layers.py"])
    raw["manifest"].update(notes=["source_sha256="+facts["files"]["layers.py"]],
        parameters=[dict(name=k+".weight", shape=[8, 8], module_group=k) for k in ("left", "right")])
    raw["blocks"] = [dict(name=k, inputs=["x"], outputs=[k], ops=[
        dict(id=k, op="linear", inputs=["x"], params=[k+".weight"], outputs=[k])])
        for k in ("right", "left")]
    sheet = review_graph(raw, plan, facts, tmp_path)
    assert "conflict/order/Branch/left/right" in sheet["checks"]
    with pytest.raises(ValueError, match="conflict/order"):
        review_graph(raw, plan, facts, tmp_path, decisions=_fill(sheet))
    fixed = patch_graph(raw, dict(graph_sha256=_digest(raw), edits=[dict(move_block="left", before="right")]))
    assert not any(k.startswith("conflict") for k in review_graph(fixed, plan, facts, tmp_path)["checks"])

    (tmp_path / "layers.py").write_text("""class Unused:
    def __init__(self):
        self.left = Linear()
        self.right = Linear()
    def forward(self, x):
        return self.right(self.left(x))
""")
    facts = extract_facts(tmp_path, sources=["layers.py"])
    raw["manifest"]["notes"] = ["source_sha256=" + facts["files"]["layers.py"]]
    assert "conflict/order/Unused/left/right" in review_graph(raw, plan, facts, tmp_path)["checks"]
    for param in raw["manifest"]["parameters"]:
        param["name"] = param["module_group"] + "_parent." + param["name"]
    for block in raw["blocks"]:
        op = block["ops"][0]
        op["params"] = [block["name"] + "_parent." + op["params"][0]]
    assert not any(k.startswith("conflict") for k in review_graph(raw, plan, facts, tmp_path)["checks"])


def test_zero_target_count_is_not_an_explicit_disable(tmp_path):
    graph, _, _ = sample(tmp_path)
    (tmp_path/"wrapper.py").write_text("""def register(config, module):
    if config.num_to_backward_prefetch > 0:
        module.set_modules_to_backward_prefetch(targets)
""")
    facts = extract_facts(tmp_path, sources=["layers.py", "wrapper.py"])
    facts["derived"].update({"config:bwd_prefetch": {"value": 0}, "execution:lifecycle": {"value": {
        "patterns": ["stack.{*}"], "evidence": [
            dict(file="wrapper.py", function="set_modules_to_prefetch", line=1)]}}})
    plan = TrainingPlan(framework_profile="pytorch_2.10_fsdp2", world_size=2, fsdp_size=2)
    changed = replace(plan, bwd_prefetch=0)
    sheet = review_graph(graph, changed, facts, tmp_path, draft_plan=plan)
    assert sheet["plan_changes"] == {"bwd_prefetch": [None, 0]}
    assert "conflict/implicit_prefetch" in sheet["checks"]
    assert "conflict/implicit_prefetch" not in review_graph(graph, plan, facts, tmp_path)["checks"]
    with pytest.raises(ValueError, match="implicit_prefetch"):
        review_graph(graph, changed, facts, tmp_path, draft_plan=plan, decisions=_fill(sheet))


def test_incremental_review_reopens_changed_scopes(tmp_path):
    graph, plan, facts = sample(tmp_path)
    graph["unknown_items"] = ["Unknown kernel scratch"]
    old = _fill(review_graph(graph, plan, facts, tmp_path))
    bound = review_graph(graph, plan, facts, tmp_path, decisions=old)
    ctx = prepare_prediction_context(bound, plan, facts=facts, evidence_root=tmp_path)
    assert predict(ctx)["ranks"][0]["evidence"]["graph_review"]["status"] == "reviewed_with_gaps"
    fresh = review_graph(graph, replace(plan, num_steps=3), facts, tmp_path, previous=bound)
    assert fresh["decisions"]["execution"]["reused_from"] == bound["agent_review"]["sha256"]
    assert fresh["decisions"]["storage"]["status"] == "pending"
    assert fresh["decisions"]["placement"]["status"] == "pending"
    (tmp_path/"layers.py").write_text("def forward(x):\n    return x\n")
    changed = extract_facts(tmp_path, sources=["layers.py"])
    with pytest.raises(ValueError, match="stale"):
        review_graph(graph, plan, changed, tmp_path, previous=bound)
    graph["manifest"]["notes"] = ["source_sha256=" + changed["files"]["layers.py"]]
    new = review_graph(graph, plan, changed, tmp_path, previous=bound)
    assert all(x["status"] == "pending" for x in new["decisions"].values())


def test_quick_is_diagnostic_and_preserves_peak(tmp_path):
    from mempred import predict_rank, prepare_candidate
    from mempred.report import write_prediction_bundle
    graph, plan, facts = sample(tmp_path)
    prepared = prepare_candidate(prepare_prediction_context(graph, plan, facts=facts, evidence_root=tmp_path))
    quick = predict_rank(prepared, quick=True)
    full = predict_rank(prepared)
    assert quick.cold_peak == full.cold_peak and quick.steady_peak == full.steady_peak
    assert quick.framework_profile["audit"]["purpose"] == "diagnostic"
    assert not quick.framework_profile["audit"]["plan_impact"]
    assert full.framework_profile["audit"]["purpose"] == "prediction"
    with pytest.raises(ValueError, match="Diagnostic"):
        write_prediction_bundle(quick, tmp_path/"sealed")


def test_scoped_cache_reuses_syntax_but_not_evidence_or_computed_results(tmp_path):
    from mempred.review import _preset_trace

    graph, plan, facts = sample(tmp_path)
    first = prepare_prediction_context(graph, plan, facts=facts, evidence_root=tmp_path)
    predict(first)
    before = _preset_trace.cache_info()
    second = prepare_prediction_context(graph, replace(plan, num_steps=3), facts=facts, evidence_root=tmp_path)
    assert predict(second)["resolved_config"]["plan"]["num_steps"] == 3
    assert _preset_trace.cache_info().hits > before.hits
    (tmp_path/"layers.py").write_text("def forward(x):\n    return x + 1\n")
    with pytest.raises(ValueError, match="changed"):
        predict(second)


def test_cli_binds_changes_and_reuses_only_checked_items(tmp_path):
    raw, _, facts = sample(tmp_path)
    plan = {"framework_profile": "pytorch_2.x_single", "sharding_strategy": "none"}
    for name, value in dict(graph=raw, facts=facts, plan=plan, new=dict(plan, num_steps=3)).items():
        (tmp_path/name).write_text(json.dumps(value))
    args = ["review-graph", "--model-graph", str(tmp_path/"graph"), "--evidence-root", str(tmp_path),
            "--facts", str(tmp_path/"facts"), "--draft-plan", str(tmp_path/"plan"), "--plan", str(tmp_path/"new")]
    assert main([*args, "--out", str(tmp_path/"sheet")]) == 0
    sheet = _fill(json.loads((tmp_path/"sheet").read_bytes()))
    sheet["decisions"]["storage"]["status"] = "unresolved"
    assert sheet["plan_changes"] == {"num_steps": [2, 3]}
    (tmp_path/"done").write_text(json.dumps(sheet))
    assert main([*args, "--decisions", str(tmp_path/"done"), "--out", str(tmp_path/"bound")]) == 0
    assert main([*args, "--reuse-review", str(tmp_path/"bound"), "--out", str(tmp_path/"second")]) == 0
    next_sheet = json.loads((tmp_path/"second").read_bytes())
    assert next_sheet["decisions"]["storage"]["status"] == "pending"
    assert next_sheet["decisions"]["override/num_steps"]["status"] == "pending"
    assert "reused_from" in next_sheet["decisions"]["execution"]
    assert main(["predict", "--quick", "--require-graph-review", "--model-graph", str(tmp_path/"bound"),
                 "--facts", str(tmp_path/"facts"), "--evidence-root", str(tmp_path),
                 "--plan", str(tmp_path/"new"), "--out", str(tmp_path/"test")]) == 0
    assert json.loads((tmp_path/"test/seal.json").read_bytes())["purpose"] == "diagnostic"


def test_partial_wrapper_and_unused_parameter_block_sealing(tmp_path):
    from mempred import run_prediction, write_prediction_bundle
    graph, plan, _ = sample(tmp_path)
    (tmp_path/"config.json").write_text('{"fsdp_apply_modules":["stack.{*}"]}')
    facts = extract_facts(tmp_path, config="config.json", sources=["layers.py"])
    graph["manifest"]["parameters"].extend([
        dict(name="stack.1.weight", shape=[8], module_group="unit"),
        dict(name="branch.weight", shape=[8], module_group="branch")])
    sheet = _fill(review_graph(graph, plan, facts, tmp_path))
    assert "stack.1" in sheet["checks"]["missing_wrapper/stack.{*}"]
    for key in ("missing_wrapper/stack.{*}", "missing_parameter/branch"):
        sheet["decisions"][key]["status"] = "unresolved"
    bound = review_graph(graph, plan, facts, tmp_path, decisions=sheet)
    report = search_configurations(bound, plan, space={}, facts=facts, evidence_root=tmp_path)
    assert report["best"] is None and report["review_required_ids"] == [0]
    assert "missing_parameter/branch" in report["history"][0]["review_blockers"]["0"]
    for quick in (False, True):
        result = run_prediction(bound, plan, facts=facts, evidence_root=tmp_path, quick=quick)
        if quick:
            write_prediction_bundle(result, tmp_path/"diag", diagnostic=True)
        else:
            with pytest.raises(ValueError, match="missing_wrapper"):
                write_prediction_bundle(result, tmp_path/"blocked")
            assert not (tmp_path/"blocked").exists()


def test_replacement_storage_and_prefetch_scope(tmp_path):
    raw, plan, facts = sample(tmp_path)
    revised = deepcopy(raw)
    revised["blocks"][0]["ops"][1]["attrs"]["save_inputs"] = []
    new = replace(plan, bwd_prefetch=0)
    kwargs = dict(draft=raw, draft_plan=plan)
    sheet = _fill(review_graph(revised, new, facts, tmp_path, **kwargs))
    key = next(k for k in sheet["checks"] if k.startswith("replacement/"))
    with pytest.raises(ValueError, match="saved"):
        review_graph(revised, new, facts, tmp_path, decisions=sheet, **kwargs)
    sheet["decisions"][key].update(saved="output", temporaries="none", workspace="none")
    with pytest.raises(ValueError, match="global scope"):
        review_graph(revised, new, facts, tmp_path, decisions=sheet, **kwargs)
    sheet["decisions"]["override/bwd_prefetch"].update(scope="global", registration_order="after wrapping")
    bound = review_graph(revised, new, facts, tmp_path, decisions=sheet, **kwargs)
    prepare_prediction_context(bound, new, facts=facts, evidence_root=tmp_path)


def test_candidate_review_binds_actual_options_and_preserves_peaks(tmp_path):
    from mempred import prepare_candidate, predict_rank, review_candidate, write_prediction_bundle
    graph, plan, facts = sample(tmp_path)
    sheet = _fill(review_graph(graph, plan, facts, tmp_path))
    raw = review_graph(graph, plan, facts, tmp_path, decisions=sheet)
    context = prepare_prediction_context(raw, plan, facts=facts, evidence_root=tmp_path)
    options = {"micro_batch": 1}
    point = prepare_candidate(context, options, rank=0)
    unbound = predict_rank(point, sensitivity=False)
    with pytest.raises(ValueError, match="recheck_candidate"):
        write_prediction_bundle(unbound, tmp_path/"bad")
    answers = review_candidate(point)
    _fill(answers["worksheet"])
    answers["worksheet"]["decisions"]["replacement/custom_op/transform"].update(
        saved="input y", temporaries="none", workspace="clone has no scratch")
    reviewed = review_candidate(point, decisions=answers)
    ctx = prepare_prediction_context(reviewed, plan, facts=facts, evidence_root=tmp_path)
    result = predict_rank(ctx, options, sensitivity=False)
    assert result.event_table == unbound.event_table
    assert result.framework_profile["audit"]["graph_review"]["blockers"] == []
    assert result.framework_profile["audit"]["sensitivity"] == "skipped"
    write_prediction_bundle(result, tmp_path/"ok")
    assert predict_rank(ctx, options).event_table == result.event_table
    with pytest.raises(ValueError, match="Candidate review inputs changed"):
        review_candidate(prepare_candidate(context, {}, rank=0), decisions=answers)
    assert "candidate" not in raw["agent_review"]


def test_automatic_storage_change_reopens_empty_candidate(tmp_path, monkeypatch):
    from dataclasses import replace
    from mempred import prepare_candidate, predict_rank, review_candidate, write_prediction_bundle
    from mempred import source_storage
    graph, plan, facts = sample(tmp_path)
    sheet = _fill(review_graph(graph, plan, facts, tmp_path))
    raw = review_graph(graph, plan, facts, tmp_path, decisions=sheet)
    width = 3

    def derive(spec, *_):
        first, last = spec.blocks
        projection, transform = first.ops
        attrs = deepcopy(transform.attrs)
        attrs["outputs"].append(dict(name="intermediate", shape=[width], dtype="fp32", requires_grad=False))
        attrs["save_outputs"] = ["intermediate"]
        first = replace(first, ops=(projection, replace(transform, attrs=attrs)))
        return replace(spec, blocks=(first, last))

    monkeypatch.setattr(source_storage, "resolve_storage", derive)

    def point(graph):
        ctx = prepare_prediction_context(graph, plan, facts=facts, evidence_root=tmp_path)
        return prepare_candidate(ctx, {}, rank=0)

    candidate = point(raw)
    result = predict_rank(candidate, sensitivity=False)
    with pytest.raises(ValueError, match="recheck_candidate"):
        write_prediction_bundle(result, tmp_path / "unreviewed")
    answers = review_candidate(candidate)
    _fill(answers["worksheet"])
    answers["worksheet"]["decisions"]["replacement/custom_op/transform"].update(
        saved="intermediate", temporaries="none", workspace="not used")
    reviewed = review_candidate(candidate, decisions=answers)
    approved = predict_rank(point(reviewed), sensitivity=False)
    assert not approved.framework_profile["audit"]["graph_review"]["blockers"]
    assert approved.event_table == result.event_table
    width = 5
    with pytest.raises(ValueError, match="changed"):
        point(reviewed)


@pytest.mark.parametrize("note", ["shape_guard=[\"x\", 0, 2]", "decoder_settings={}",
                                  "decoder_forward_sites=local.forward"])
def test_revision_cannot_remove_selection_evidence(tmp_path, note):
    graph, plan, facts = sample(tmp_path)
    draft = deepcopy(graph)
    draft["manifest"]["notes"].append(note)
    with pytest.raises(ValueError, match="Cannot drop source evidence"):
        review_graph(graph, plan, facts, tmp_path, draft=draft)


def test_search_review_all_ranks_and_export_only_after_binding(tmp_path):
    graph, plan, facts = sample(tmp_path)
    plan = replace(plan, world_size=2)
    bound = review_graph(graph, plan, facts, tmp_path, decisions=_fill(review_graph(graph, plan, facts, tmp_path)))
    (tmp_path / "facts.json").write_text(json.dumps(facts))
    (tmp_path / "plan.json").write_text(json.dumps(dict(framework_profile=plan.framework_profile,
                                                         sharding_strategy="none", world_size=2)))
    (tmp_path / "space.json").write_text('{"micro_batch":[1]}')
    base_args = ["--facts", str(tmp_path / "facts.json"), "--evidence-root", str(tmp_path),
                 "--plan", str(tmp_path / "plan.json")]
    graph_path = tmp_path / "bound.json"
    graph_path.write_text(json.dumps(bound))
    for n in range(3):
        export = tmp_path / f"plans{n}"
        path = tmp_path / f"report{n}.json"
        inputs = [*base_args, "--model-graph", str(graph_path)]
        code = main(["search", *inputs, "--require-graph-review", "--space", str(tmp_path / "space.json"),
                     "--out", str(path), "--export-dir", str(export)])
        report = json.loads(path.read_bytes())
        row = report["history"][0]
        if n == 2:
            assert code == 0 and report["complete"] and not report["review_required_ids"]
            assert report["best"]["choice"] == {"micro_batch": 1}
            assert (export / "minimum/choice.json").is_file()
            break
        assert code == 2 and report["best"] is None and report["solutions"] == {}
        assert not (export / "minimum").exists()
        assert set(row["review_blockers"]) == {str(i) for i in range(n, 2)}
        pending = export / "review_required/0.json"
        assert json.loads(pending.read_bytes()) == {"micro_batch": 1}
        cmd = ["review-graph", *inputs, "--options", str(pending), "--rank", str(n)]
        todo = tmp_path / f"todo{n}.json"
        assert main([*cmd, "--out", str(todo)]) == 0
        answers = json.loads(todo.read_bytes())
        sheet = _fill(answers["worksheet"])
        sheet["decisions"]["replacement/custom_op/transform"].update(
            saved="input y", temporaries="none", workspace="no scratch")
        todo.write_text(json.dumps(answers))
        graph_path = tmp_path / f"bound{n}.json"
        assert main([*cmd, "--decisions", str(todo), "--out", str(graph_path)]) == 0
    # A review is scoped to its choice. A changed receipt invalidates the old search history.
    ctx = prepare_prediction_context(json.loads(graph_path.read_bytes()), plan, facts=facts, evidence_root=tmp_path)
    with pytest.raises(ValueError, match="same workload"):
        search_configurations(ctx, space={"micro_batch": [1]},
                              resume_from=json.loads((tmp_path / "report0.json").read_bytes()))


def test_scoped_prefetch_and_immutable_manifest_lookup(tmp_path):
    from mempred import run_prediction
    graph, _, _ = sample(tmp_path)
    manifest = ModelGraphSpec.from_dict(graph).manifest
    name = manifest.parameters[0].name
    manifest.param_map().clear()
    assert manifest.resolve_owner_param(name) is manifest.parameters[0]
    assert replace(manifest, parameters=()).param_map() == {}
    plan = TrainingPlan(framework_profile="pytorch_2.10_fsdp2", world_size=2, fsdp_size=2,
                        disable_implicit_prefetch_units=("unit",))
    assert plan.effective_bwd_prefetch == 1
    with pytest.raises(ValueError, match="Scoped implicit"):
        replace(plan, bwd_prefetch=0)
    with pytest.raises(ValueError, match="active preset units"):
        run_prediction(graph, replace(plan, disable_implicit_prefetch_units=("unknown",)))
    assert run_prediction(graph, plan).steady_peak


def test_reuse_definition_without_reusing_workload_decisions(tmp_path):
    graph, plan, facts = sample(tmp_path)
    sheet = _fill(review_graph(graph, plan, facts, tmp_path))
    old = review_graph(graph, plan, facts, tmp_path, decisions=sheet)
    graph["dims"]["B"] = 4
    new = review_graph(graph, plan, facts, tmp_path, previous=old)
    assert {k for k,v in new["decisions"].items() if v.get("reused_from")} == {"implementation", "environment"}
    assert new["decisions"]["storage"]["status"] == "pending"
