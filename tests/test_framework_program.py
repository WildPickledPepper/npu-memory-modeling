"""The same model must follow the supplied program, not a trainer-name heuristic."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from mempred.engine import _simulate
from mempred import FrameworkSpec, ModelGraphBuilder, TrainingPlan, inspect_framework, run_prediction
from mempred.cli import main
from mempred.frameworks import FSDP2Runtime

EX = Path(__file__).resolve().parents[1] / "skills/npu-memory-modeling/examples"


@pytest.fixture
def example():
    b = ModelGraphBuilder("projection")
    w = b.add_param("w", "projection", (128, 128))
    x = b.add_input("x", (2, 128), requires_grad=True)
    with b.block("projection", wrap_unit="projection", inputs=(x,)):
        y = b.linear(x, w, id="projection")
    with b.block("loss", inputs=(y,), is_loss_block=True):
        b.square_mean_loss(y)
    return (b.build(), TrainingPlan.from_json(EX / "demo_plan.json"),
            FrameworkSpec.from_json(EX / "demo_framework.json"))


def test_switch_program_moves_peak_without_preset(example, monkeypatch):
    graph, plan, spec = example
    monkeypatch.setattr(FSDP2Runtime, "__init__", lambda *a, **k: pytest.fail("preset used"))
    early = _simulate(graph, plan, framework_spec=spec)
    assert early.framework_profile["audit"]["mode"] == "evidence_checked"
    assert not any(row["op"].startswith("fsdp.") for row in early.event_table)
    rules = spec.data["rules"]
    release = rules["pre_backward"].pop(3)
    rules["post_backward"].insert(3, rules["post_backward"].pop(0))
    rules["post_backward"].insert(3, release)
    for phase in ("pre_backward", "post_backward"):
        spec.data["evidence"][phase] = {"status": "assumed", "note": "Retain both buffers until reduce"}
    with pytest.raises(ValueError, match="allow-assumptions"):
        _simulate(graph, plan, framework_spec=spec)
    late = _simulate(graph, plan, framework_spec=spec, allow_assumptions=True)
    assert early.framework_profile["audit"]["evidence"]["pre_backward"]["status"] == "source_verified"
    assert late.framework_profile["audit"]["mode"] == "scenario"
    assert any("Retain both buffers" in item for item in late.unknown_items)
    assert late.static_ledger == early.static_ledger
    assert early.steady_peak["op"] == "projection.backward"
    assert late.steady_peak["op"] == "reduce.projection"
    assert late.steady_peak["peak_bytes"] > early.steady_peak["peak_bytes"]
    assert late.event_table[-1]["after_bytes"] == late.static_ledger.resident_steady_bytes


def test_alias_lifetime_and_callback(example):
    graph, plan, spec = example
    rules = spec.data["rules"]
    rules["pre_backward"].insert(3, {"action": "alias", "name": "inflight", "source": "packed"})
    rules["final_callback"] = [{"action": "wait", "name": "inflight"}, {"action": "release", "name": "inflight"}]
    for phase in ("pre_backward", "final_callback"):
        spec.data["evidence"][phase] = {"status": "assumed", "note": "Exercise retained alias"}
    result = _simulate(graph, plan, framework_spec=spec, allow_assumptions=True)
    rows = [r for r in result.event_table if r["step"] == 2 and r["phase"] == "backward"]
    assert next(r for r in rows if r["op"] == "release.packed.projection")["free_bytes"] == 0
    assert next(r for r in rows if r["op"] == "release.inflight.projection")["free_bytes"] == 128 * 128 * 2


def test_unverified_or_incompatible_program_never_guesses(example):
    graph, plan, spec = example
    with pytest.raises(ValueError, match="FrameworkSpec"):
        run_prediction(graph, TrainingPlan())
    with pytest.raises(ValueError, match="not a preset"):
        _simulate(graph, replace(plan, framework_profile="pytorch_2.10_fsdp2"), framework_spec=spec)
    with pytest.raises(ValueError, match="TrainingPlan changed"):
        spec.audit(replace(plan, cpu_offload_params=True))
    spec.data["evidence"]["post_backward"] = {"status": "unknown"}
    with pytest.raises(ValueError, match="post_backward"):
        _simulate(graph, plan, framework_spec=spec, allow_assumptions=True)


def test_evidence_index_does_not_execute_source(tmp_path, example):
    _, plan, _ = example
    path = tmp_path / "train.py"
    path.write_text("raise RuntimeError('never import me')\n", encoding="utf-8")
    data = inspect_framework(plan, tmp_path, ["train.py"])
    data.update(framework="test", version="1")
    assert all(e["status"] == "unknown" for e in data["evidence"].values())
    path.write_text("pass\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Evidence changed"):
        FrameworkSpec(data, tmp_path).audit(plan)
    with pytest.raises(ValueError, match="evidence root"):
        inspect_framework(plan, tmp_path, [str(path.resolve())])


@pytest.mark.parametrize("bad,reason", [
    ({"action": "release", "name": "packed"}, "not live"),
    ({"action": "allocate", "name": "weight", "category": "workspace", "bytes": 10, "dtype": "uint8"}, "duplicate"),
    ({"action": "allocate", "name": "leak", "category": "workspace", "bytes": 10, "dtype": "uint8"}, "Unreleased"),
    ({"action": "execute"}, "unsupported action"),
])
def test_invalid_storage_programs_fail(example, bad, reason):
    graph, plan, spec = example
    spec.data["rules"]["pre_backward"].append(bad)
    spec.data["evidence"]["pre_backward"] = {"status": "assumed", "note": "Fault injection"}
    with pytest.raises(ValueError, match=reason):
        _simulate(graph, plan, framework_spec=spec, allow_assumptions=True)


def test_cli_audit_and_sealed_program(tmp_path):
    args = ["--plan", str(EX / "demo_plan.json"), "--framework-spec", str(EX / "demo_framework.json")]
    assert main(["check-framework", *args]) == 0
    facts = tmp_path / "facts.json"
    assert main(["extract-facts", "--evidence-root", str(EX), "--config", "demo_train_args.json",
                 "--source", "demo_trainer.py", "--out", str(facts)]) == 0
    assert main(["predict", *args, "--out", str(tmp_path),
                 "--facts", str(facts), "--evidence-root", str(EX),
                 "--model-graph", str(EX / "qwen25_0.5b_graph.json")]) == 0
    summary = json.loads((tmp_path / "prediction_summary.json").read_text(encoding="utf-8"))
    profile = summary["framework_profile"]
    assert profile["framework"] == "DemoSync"
    assert profile["audit"]["strict"] is True
    assert profile["framework_spec"]["rules"]["post_backward"]
    assert len(profile["audit"]["spec_sha256"]) == 64
    seal = json.loads((tmp_path / "seal.json").read_text(encoding="utf-8"))
    assert seal["framework_spec_sha256"] == profile["audit"]["spec_sha256"]
