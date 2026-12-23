"""Counterfactual graph reconstruction and shared batch review at the search boundary."""
import json

import pytest

from mempred import (TrainingPlan, extract_facts, predict, prepare_candidate, prepare_prediction_context,
                     review_candidate, search_configurations)
from mempred.cli import main
from mempred.graph_review import review_graph


def model(root, batch=1, cards=1, *, guarded=True):
    path = root / "net.py"
    source = """from torch import nn
raise AssertionError('never import model code')
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(8,4)
    def forward(self,x):
        if x.size(0) > 1:
            return self.fc(x).sigmoid()
        return self.fc(x)
"""
    if not guarded:
        source = source.split("        if x.size")[0] + "        return self.fc(x)\n"
    path.write_text(source)
    sig = dict(class_name="Net", weight_dtype="bf16", inputs={"x": dict(shape=[batch, 8], dtype="bf16")},
               loss="cross_entropy", labels_shape=[batch])
    (root / "sig.json").write_text(json.dumps(sig))
    plan = dict(framework_profile="pytorch_2.x_single", sharding_strategy="none",
                world_size=cards, grad_accum_steps=2 // batch)
    (root / "plan.json").write_text(json.dumps(plan))
    return prepare_prediction_context(model_source=path, signature=sig, plan=TrainingPlan.from_dict(plan),
                                      evidence_root=root, facts=extract_facts(root, sources=["net.py"]))


@pytest.mark.parametrize("start", [1, 2])
def test_search_rebuilds_only_the_changed_branch_and_replays(tmp_path, start):
    ctx = model(tmp_path, start)
    space = {"micro_batch": [1, 2]}
    result = search_configurations(ctx, space=space, stop_on_unresolved=True, prune=False)
    assert result["complete"] and result["best"]["micro_batch"] == 2
    assert result["global_batch"] == 2 and result["best"]["grad_accum_steps"] == 1
    for row in result["history"]:
        assert row["graph_rebuilt"] == (row["micro_batch"] != start)
        assert row["rank_peaks_bytes"] == predict(ctx, row["choice"])["rank_peaks"]
        assert row["peak_bytes"] == {1: 504, 2: 432}[row["micro_batch"]]
    graph_only = search_configurations(ctx.graph, ctx.plan, space=space, stop_on_unresolved=True)
    assert not graph_only["complete"] and graph_only["stop_reason"] == "unresolved_pause"
    assert graph_only["unresolved"] == 1 and not graph_only["rejected"]
    (tmp_path / "net.py").write_text("changed")
    with pytest.raises(ValueError, match="changed|mismatch"):
        search_configurations(ctx, space=space)


def reply(queue):
    return dict(queue=queue["queue"], answers={
        key: dict(status="checked", basis="direct", impact="none", sources=["net.py:8"], note="Fixture branch")
        for key in queue["questions"]})


def test_cli_rebuild_and_batch_recheck_before_ranking(tmp_path):
    model(tmp_path)
    work = tmp_path / "review"
    (tmp_path / "space.json").write_text('{"micro_batch":[1,2]}')
    source = ["--model-source", str(tmp_path / "net.py"), "--signature", str(tmp_path / "sig.json"),
              "--plan", str(tmp_path / "plan.json"), "--evidence-root", str(tmp_path), "--global-batch", "2"]
    args = ["search", *source, "--space", str(tmp_path / "space.json"), "--review-dir", str(work)]
    answers = tmp_path / "answers.json"
    for i in range(3):
        out = tmp_path / f"result{i}.json"
        extra = ["--review-responses", str(answers)] if i else []
        code = main([*args, "--out", str(out), *extra])
        result = json.loads(out.read_bytes())
        queue = json.loads((work / "work/queue.json").read_bytes())
        assert not queue["invalid"] and not result["review_batch"]["errors"], queue
        if i == 0:
            assert code == 2 and result["best"] is None and result["review_required"] == 2
            assert queue["shared_checks_saved"] and queue["counts"] == {"base": 2}
        elif i == 1:
            assert code == 0 and result["best"]["micro_batch"] == 1 and not result["complete"]
        else:
            assert code == 0 and result["best"]["peak_bytes"] == 432 and result["complete"]
            assert result["best"]["graph_rebuilt"] and not result["screening_only"]
            assert result["best"]["review_status"]["0"].startswith("reviewed")
            break
        answers.write_text(json.dumps(reply(queue)))
    options = tmp_path / "options.json"
    options.write_text(json.dumps(result["best"]["choice"]))
    assert main(["predict", *source, "--options", str(options), "--out", str(tmp_path / "single")]) == 0
    single = json.loads((tmp_path / "single/prediction_summary.json").read_bytes())
    assert single["steady_peak"]["peak_bytes"] == result["best"]["steady_bytes"]


def test_bound_graph_batch_waits_for_both_ranks(tmp_path):
    ctx = model(tmp_path, cards=2, guarded=False)
    raw = ctx.graph
    sheet = review_graph(raw, ctx.plan, ctx.facts, tmp_path)
    for a in sheet["decisions"].values():
        a.update(status="checked", sources=["net.py:8"], note="fixture")
    graph = review_graph(raw, ctx.plan, ctx.facts, tmp_path, decisions=sheet)
    args = dict(plan=ctx.plan, facts=ctx.facts, evidence_root=tmp_path, space={"micro_batch": [2]},
                review_dir=tmp_path / "review")
    qpath = tmp_path / "review/work/queue.json"
    first = search_configurations(graph, **args)
    assert first["review_batch"]["counts"] == {"candidate": 2}
    q = json.loads(qpath.read_bytes())
    response = reply(q)
    response["answers"] = {k: v for k, v in response["answers"].items()
                           if all(t[0].endswith("rank0") for t in q["questions"][k]["targets"])}
    partial = search_configurations(graph, **args, review_responses=response)
    assert partial["best"] is None and not partial["complete"]
    assert partial["review_batch"]["counts"] == {"ready": 1, "candidate": 1}
    done = search_configurations(graph, **args, review_responses=reply(json.loads(qpath.read_bytes())))
    assert done["complete"] and done["best"]["rank_peaks_bytes"] == first["history"][0]["rank_peaks_bytes"]
    assert set(done["best"]["review_status"]) == {"0", "1"}


def test_material_gap_does_not_promote_lower_trial(tmp_path):
    ctx = model(tmp_path)
    work = tmp_path / "review"
    args = dict(space={"micro_batch": [1, 2]}, review_dir=work)
    first = search_configurations(ctx, **args)
    assert first["review_required_ids"] == [1, 0]
    queue = lambda: json.loads((work / "work/queue.json").read_bytes())
    second = search_configurations(ctx, **args, review_responses=reply(queue()))
    assert second["review_batch"]["counts"] == {"ready": 1, "candidate": 1}
    q = queue()
    response = reply(q)
    key = next(iter(q["questions"]))
    response["answers"][key].update(status="unresolved", basis="partial", impact="material")
    final = search_configurations(ctx, **args, review_responses=response)
    assert final["review_batch"]["blockers"] == {"trial1_rank0": [q["questions"][key]["check"]]}
    assert final["best"]["micro_batch"] == 1 and final["review_required_ids"] == [1]
    assert final["top_ids"] == [0] and not final["complete"]
    with pytest.raises(ValueError, match="Stale"):
        search_configurations(ctx, **args, review_responses=response)


def test_unsupported_new_branch_never_reports_complete(tmp_path):
    ctx = model(tmp_path)
    path = tmp_path / "net.py"
    path.write_text(path.read_text().replace("self.fc(x).sigmoid()", "unknown_kernel(x)"))
    ctx = prepare_prediction_context(model_source=path, signature=json.loads((tmp_path / "sig.json").read_bytes()),
                                     plan=ctx.plan)
    report = search_configurations(ctx, space={"micro_batch": [1, 2]})
    assert report["best"]["micro_batch"] == 1 and not report["complete"]
    assert report["stop_reason"] == "unresolved" and not report["rejected"]
    assert "Rebuild source graph" in report["history"][1]["unresolved"]


def test_cross_framework_batch_compares_all_pinned_families(tmp_path):
    ctx = model(tmp_path, cards=2)
    work = tmp_path / "batch"
    args = dict(space="auto", budget=8, review_dir=work)
    first = search_configurations(ctx, **args)
    assert first["review_batch"]["cases"] == 16 and not first["review_batch"]["skipped"]
    assert first["best"] is None and first["review_required"] == 8
    qpath = work / "work/queue.json"
    second = search_configurations(ctx, **args, review_responses=reply(json.loads(qpath.read_bytes())))
    assert second["review_batch"]["counts"] == {"candidate": 16}
    queue = json.loads(qpath.read_bytes())
    responses = reply(queue)
    for key, item in queue["questions"].items():
        if item["check"] in ("override/fwd_prefetch", "override/bwd_prefetch"):
            responses["answers"][key].update(scope="global", registration_order="fixture")
    done = search_configurations(ctx, **args, review_responses=responses)
    assert done["review_batch"]["counts"] == {"ready": 16}
    assert not done["review_required_ids"]
    assert set(done["framework_best_ids"]) == {"pytorch", "deepspeed", "megatron_core", "mindspeed", "fsdpturbo"}
    for family, index in done["framework_best_ids"].items():
        row = done["history"][index]
        assert row["framework"] == family
        assert row["rank_peaks_bytes"] == predict(ctx, row["choice"])["rank_peaks"]
        if family != "pytorch":
            for rank in ("0", "1"):
                review = row["source_events"][rank]["graph_review"]
                assert review["status"] == "reviewed_with_gaps" and review["evidence_mode"] == "preset"
                assert review["target_baseline"] == row["framework_baseline"]
                assert "target_framework" in review["unresolved"]
    assert done["best"]["peak_bytes"] == min(r["peak_bytes"] for r in first["history"] if "peak_bytes" in r)


def test_target_sources_are_isolated_and_bound_to_candidate(tmp_path):
    ctx = model(tmp_path, cards=2)
    (tmp_path / "original.py").write_text("original = True\n")
    (tmp_path / "target.py").write_text("target = True\n")
    base = extract_facts(tmp_path, sources=["net.py", "original.py"])
    sources = {"deepspeed": {"sources": ["target.py"]}}
    work = tmp_path / "batch"
    args = dict(plan=ctx.plan, facts=base, framework_sources=sources, evidence_root=tmp_path,
                space={"sharding_strategy": ["zero2"]}, review_dir=work)
    first = search_configurations(ctx.graph, **args)
    assert first["review_batch"]["cases"] == 2
    qpath = work / "work/queue.json"
    second = search_configurations(ctx.graph, **args, review_responses=reply(json.loads(qpath.read_bytes())))
    assert second["review_batch"]["counts"] == {"candidate": 2}
    folder = work / "work/cases/trial0_rank0"
    evidence = json.loads((folder / "candidate_facts.json").read_bytes())
    assert set(evidence["files"]) == {"target.py", "net.py"}
    sheet = json.loads((folder / "candidate.json").read_bytes())["worksheet"]
    baseline = sheet["target_baseline"]
    assert baseline["key"] == "deepspeed@0.19.9/zero2" and baseline["evidence_mode"] == "indexed"
    assert "override/framework_profile" not in sheet["checks"] and "framework_profile" in baseline["derived_fields"]
    assert "override/runtime_spec" not in sheet["checks"] and baseline["communication"] == ["reduce_scatter"]
    assert baseline["verification"]["pending"] and "implementation" in sheet["decisions"]
    assert sheet["decisions"]["implementation"].get("reused_from")
    q = json.loads(qpath.read_bytes())
    response = reply(q)
    for item in response["answers"].values():
        item.update(sources=["target.py:1"])
    key = next(k for k, item in q["questions"].items() if item["check"] == "placement")
    response["answers"][key]["sources"] = ["original.py:1"]
    partial = search_configurations(ctx.graph, **args, review_responses=response)
    assert key in partial["review_batch"]["invalid"] and partial["best"] is None
    fix = reply(json.loads(qpath.read_bytes()))
    fix["answers"][key]["sources"] = ["target.py:1"]
    final = search_configurations(ctx.graph, **args, review_responses=fix)
    assert final["complete"] and final["framework_best_ids"] == {"deepspeed": 0}
    assert final["best"]["source_events"]["0"]["graph_review"]["evidence_mode"] == "indexed"
    # A replacement target report must not be able to reuse either the queue or its receipts.
    bound = json.loads((folder / "reviewed.json").read_bytes())
    (tmp_path / "target.py").write_text("target = False\n")
    new = prepare_prediction_context(bound, ctx.plan, facts=base, framework_sources=sources, evidence_root=tmp_path)
    with pytest.raises(ValueError, match="Candidate review inputs changed"):
        prepare_candidate(new, final["best"]["choice"], rank=0)
    with pytest.raises(ValueError, match="Search review inputs changed"):
        search_configurations(ctx.graph, **args)
