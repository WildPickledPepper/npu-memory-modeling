"""Source-driven fault injection. All fixtures are synthetic and run on CPU."""
import json
from pathlib import Path

import pytest

from mempred import FrameworkSpec, TrainingPlan, inspect_framework, run_prediction
from mempred.facts import extract_facts, pending_questions
from mempred.ir import ModelGraphSpec

EX = Path(__file__).resolve().parents[1] / "skills/npu-memory-modeling/examples"


@pytest.fixture
def program(tmp_path):
    plan = TrainingPlan.from_json(EX / "demo_plan.json")
    (tmp_path / "args.json").write_bytes((EX / "demo_train_args.json").read_bytes())
    sources = {
        "pkg/entry.py": "from .math_ops import scale as helper\n"
                        "class Worker:\n"
                        "    def update(self, x, y):\n"
                        "        self._update(x, y)\n"
                        "    def _update(self, x, y):\n"
                        "        helper(x, y)\n",
        "pkg/math_ops.py": "raise RuntimeError('never execute this')\n"
                           "def scale(x, y):\n"
                           "    if single:\n"
                           "        y.copy_(x / divisor)\n"
                           "    else:\n"
                           "        y.copy_(x)\n",
        "other/math_ops.py": "def scale(x, y):\n    y.copy_(x * 3)\n",
        "demo_trainer.py": (EX / "demo_trainer.py").read_text(encoding="utf8"),
    }
    for path, content in sources.items():
        (tmp_path / path).parent.mkdir(exist_ok=True)
        (tmp_path / path).write_text(content, encoding="utf8")
    data = json.loads((EX / "demo_framework.json").read_bytes())
    (tmp_path / "demo_plan.json").write_bytes((EX / "demo_plan.json").read_bytes())
    data["files"].update(inspect_framework(plan, tmp_path, list(sources))["files"])
    data["evidence"]["before_optimizer"] = {
        "status": "source_verified", "file": "pkg/entry.py", "lines": [3, 4], "note": "update"
    }
    data["rules"]["before_optimizer"] = [
        {"action": "allocate", "name": name, "bytes": 2048, "category": "workspace", "dtype": "fp32"}
        for name in ("x", "y")
    ] + [{"action": "release", "name": name} for name in ("x", "y")]
    facts = extract_facts(tmp_path, config="args.json", sources=list(sources))
    graph = ModelGraphSpec.from_json(EX / "qwen25_0.5b_graph.json")
    return graph, plan, FrameworkSpec(data, tmp_path).bind_review(plan), facts


def test_helper_copy_requires_review_and_live_equal_shape_storage(program):
    graph, plan, spec, facts = program
    info = spec.audit(plan)["source_analysis"]
    site, = info["copy_temporaries"]
    assert site["file"] == "pkg/math_ops.py" and site["line"] == 4
    assert site["guards"] == ["single"]
    assert len(site["via"]) == 2
    opts = dict(facts=facts, evidence_root=spec.evidence_root)
    pending = run_prediction(graph, plan, framework_spec=spec, **opts)
    assert any("pkg/math_ops.py:4" in s for s in pending.unknown_items)
    rules = spec.data["rules"]["before_optimizer"]
    rules.insert(2, {"action": "copy_temp", "site": site["site"], "source": "x",
                     "target": "y", "dtype": "fp32"})
    result = run_prediction(graph, plan, framework_spec=spec.bind_review(plan), **opts)
    rows = [r for r in result.event_table if r["op"].startswith("copy_temp.")]
    assert rows[0]["alloc_bytes"] == 2048 and rows[1]["free_bytes"] == 2048
    impacts = [r for r in result.framework_profile["audit"]["peak_impact"] if r.get("site") == site["site"]]
    assert sorted(i for r in impacts for i in r["events"]) == [r["event_id"] for r in rows]
    rules[1]["bytes"] = 1024
    with pytest.raises(ValueError, match="element count"):
        run_prediction(graph, plan, framework_spec=spec.bind_review(plan), **opts)
    rules[1]["bytes"] = 2048
    rules[2]["unit"] = "nonexistent"
    with pytest.raises(ValueError, match="never executed"):
        run_prediction(graph, plan, framework_spec=spec.bind_review(plan), **opts)


def test_site_exclusion_requires_rebinding_and_surfaces_reason(program):
    _, plan, spec, _ = program
    site = spec.audit(plan)["source_analysis"]["copy_temporaries"][0]["site"]
    item = spec.data["evidence"]["before_optimizer"]
    item["excluded_temporaries"] = {site: "single is false on this process group"}
    with pytest.raises(ValueError, match="stale review"):
        spec.audit(plan)
    analysis = spec.bind_review(plan).audit(plan)["source_analysis"]
    assert not analysis["pending"]
    assert analysis["copy_temporaries"][0]["status"] == "excluded"
    item["excluded_temporaries"] = {"wrong.py:3:0": "stale"}
    with pytest.raises(ValueError, match="stale copy_temp"):
        spec.bind_review(plan)


def test_unknown_calls_cycles_and_duplicate_module_names_are_visible():
    from mempred.source_audit import CallIndex
    index = CallIndex({
        "entry.py": b"from shared import f\ndef recurse():\n    recurse()\n    f()\n    dynamic.run()\n",
        "a/shared.py": b"def f(): pass",
        "b/shared.py": b"def f(): pass",
    })
    result = index.trace({"pre_forward": {"status": "source_verified", "file": "entry.py",
                                           "lines": [2, 3]}}, {"pre_forward": []}, lambda _: [])
    assert sum(not c.get("repeated") for c in result["calls"]) == 1
    assert result["calls"][-1]["repeated"]
    assert {gap["reason"] for gap in result["unresolved_calls"]} == {"ambiguous", "external_or_dynamic"}


@pytest.mark.parametrize("argument", ["adjust", "hook=adjust"])
def test_registered_callback_tracks_guard_and_unresolved_factory(argument):
    from mempred.source_audit import CallIndex

    code = ("def adjust(grad):\n    dst.copy_(grad / 2)\n"
            "def install(x):\n    if enabled:\n"
            f"        x.register_hook({argument})\n"
            "        x.register_hook(factory())\n")
    result = CallIndex({"hooks.py": code}).trace({}, {"post_backward": []}, lambda _: [], request={})
    site, = result["copy_temporaries"]
    assert site["phase"] == "post_backward" and site["guards"] == ["enabled"]
    gap, = result["unresolved_calls"]
    assert gap["reason"] == "unknown_callback" and gap["call"] == "factory()"
    assert gap["guards"] == ["enabled"]


def test_trainer_path_points_to_modeled_phase_without_second_allocation():
    from mempred.source_audit import CallIndex
    index = CallIndex({"train.py": b"def post_backward(x):\n    y.copy_(x / 2)\ndef train():\n    post_backward(x)\n"})
    rules = {"post_backward": [{"action": "copy_temp", "site": "train.py:2:4"}]}
    info = index.trace({}, rules, lambda _: [], request={"trainer": "train.py", "entry": "train"})
    assert not info["pending"]
    assert {r["phase"]: r["status"] for r in info["copy_temporaries"]} == {
        "post_backward": "modeled", "trainer": "see_phase"}


def test_source_verification_accepts_helper_and_deferred_reference(tmp_path):
    plan = TrainingPlan.from_json(EX / "demo_plan.json")
    (tmp_path / "train.py").write_text("from helper import leave\nleave(group, weight)\ngroup.publish(shard)\n")
    (tmp_path / "helper.py").write_text("def leave(group, x):\n    group.release(x)\n")
    data = inspect_framework(plan, tmp_path, ["train.py", "helper.py"])
    data.update(framework="demo", version="1")
    for key in data["evidence"]:
        data["evidence"][key] = {"status": "assumed", "note": "synthetic"}
    for key in ("post_backward", "schedule"):
        data["evidence"][key] = dict(status="source_verified", file="train.py", lines=[2, 3], note="helper")
    rules = data["rules"]["post_backward"] = [
        dict(action="release", name="weight"),
        dict(action="allocate", name="shard", category="workspace", bytes=128, dtype="grad"),
        dict(action="publish", name="shard"),
        dict(action="release", name="other", until="final_callback")]
    spec = FrameworkSpec(data, tmp_path)
    assert any("implicit retention" in w for w in spec.bind_review(plan).audit(plan)["warnings"])
    rules[0], rules[2] = rules[2], rules[0]
    with pytest.raises(ValueError, match="order contradicts"):
        spec.bind_review(plan)


def test_graph_faults_and_manifest(tmp_path):
    import hashlib
    from mempred.facts import audit_graph
    graph = ModelGraphSpec.from_json(EX / "qwen25_0.5b_graph.json")
    plan = TrainingPlan.from_json(EX / "demo_plan.json")
    (tmp_path / "model.json").write_text('{"vocab_size":151936,"hidden_size":896}')
    (tmp_path / "config.json").write_text('{"seq_len":2048,"model_config_path":"model.json"}')
    (tmp_path / "kernel.cpp").write_text("allocate(accum, fp32);")
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.iterdir()}
    (tmp_path / "manifest.json").write_text(json.dumps(hashes))
    opts = dict(config="config.json", input_manifest="manifest.json", sources=["kernel.cpp"])
    facts = extract_facts(tmp_path, **opts)
    attrs = graph.blocks[0].ops[0].attrs
    assert audit_graph(graph, plan, facts, tmp_path)["backend"]
    attrs.update(backward_accum_dtype="none", backward_accum_evidence={
        "file": "kernel.cpp", "lines": [1, 1], "value": "fp32"})
    with pytest.raises(ValueError, match="backward_accum_evidence"):
        audit_graph(graph, plan, facts, tmp_path)
    attrs["backward_accum_dtype"] = "fp32"
    assert set(audit_graph(graph, plan, facts, tmp_path)["checked"]) == {"S", "H", "V"}
    for dim in ("S", "V"):
        graph.dims[dim] *= 2
        with pytest.raises(ValueError, match=f"Graph {dim}"):
            audit_graph(graph, plan, facts, tmp_path)
        graph.dims[dim] //= 2
    (tmp_path / "config.json").write_text('{"seq_len":4096}')
    with pytest.raises(ValueError, match="modified original"):
        extract_facts(tmp_path, **opts)


def test_no_bulk_question_resolution(program):
    _, plan, spec, facts = program
    facts["questions"] = {"a": "first", "b": "second"}
    item = spec.data["evidence"]["before_optimizer"]
    item["resolves"] = ["a", "b"]
    with pytest.raises(ValueError, match="individual"):
        pending_questions(facts, spec.bind_review(plan).audit(plan))
    del item["resolves"]
    item["question_reviews"] = {
        "a": {"file": "pkg/entry.py", "lines": [3, 4], "note": "direct self call"},
        "b": {"file": "pkg/math_ops.py", "lines": [3, 4], "note": "conditional division"},
    }
    assert pending_questions(facts, spec.bind_review(plan).audit(plan)) == []
    item["question_reviews"]["b"] = item["question_reviews"]["a"]
    with pytest.raises(ValueError, match="identical answer"):
        spec.bind_review(plan)


def test_cli_reports_unresolved_helper_in_bundle(program, tmp_path, capsys):
    from mempred.cli import main
    graph, _, spec, facts = program
    graph.to_json(tmp_path / "graph.json")
    for name, payload in (("spec.json", spec.data), ("facts.json", facts)):
        (tmp_path / name).write_text(json.dumps(payload), encoding="utf8")
    args = ["--plan", str(tmp_path / "demo_plan.json"), "--framework-spec", str(tmp_path / "spec.json"),
            "--facts", str(tmp_path / "facts.json"), "--evidence-root", str(tmp_path)]
    assert main(["check-framework", *args]) == 0
    report = json.loads(capsys.readouterr().out)
    assert "pkg/math_ops.py:4" in report["source_analysis"]["pending"][0]
    assert main(["predict", *args, "--model-graph", str(tmp_path / "graph.json"), "--out", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out/seal.json").exists()


def test_sensitivity_can_replay_temp_and_avoids_counting_alias_twice(program):
    from mempred.uncertainty import analyze_uncertainty
    graph, plan, spec, facts = program
    site = spec.audit(plan)["source_analysis"]["copy_temporaries"][0]["site"]
    rules = spec.data["rules"]["before_optimizer"]
    rules[2:2] = [
        {"action": "alias", "name": "shared", "source": "x"},
        {"action": "copy_temp", "source": "shared", "target": "y", "site": site, "dtype": "compute"},
        {"action": "release", "name": "shared"},
    ]
    bound = spec.bind_review(plan)
    opts = dict(framework_spec=bound, facts=facts, evidence_root=spec.evidence_root)
    result = run_prediction(graph, plan, **opts)
    assert next(r for r in result.event_table if r["op"].startswith("copy_temp."))["alloc_bytes"] == 1024
    check = analyze_uncertainty(graph, plan, [{"name": "same", "rules": {"before_optimizer": rules}}], **opts)
    assert check["alternatives"][0]["delta_bytes"] == 0


def test_inactive_nested_definition_and_shadowed_helper_are_not_followed():
    from mempred.source_audit import CallIndex
    index = CallIndex({"a.py": b"def scale(x): y.copy_(x / factor)\n"
                               b"def invoke(scale):\n    def unused(): y.copy_(x / factor)\n    scale(x)\n"
                               b"invoke(other)\n"})
    result = index.trace({"post_backward": {"status": "source_verified", "file": "a.py",
                                             "lines": [5, 5]}}, {"post_backward": []}, lambda _: [])
    assert not result["copy_temporaries"]
    assert result["unresolved_calls"][0]["call"] == "scale"
