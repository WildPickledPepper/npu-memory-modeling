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
    assert "mode" not in early.framework_profile["audit"]
    assert not any(row["op"].startswith("fsdp.") for row in early.event_table)
    rules = spec.data["rules"]
    release = rules["pre_backward"].pop(3)
    rules["post_backward"].insert(3, rules["post_backward"].pop(0))
    rules["post_backward"].insert(3, release)
    for phase in ("pre_backward", "post_backward"):
        spec.data["evidence"][phase] = {"status": "assumed", "note": "Retain both buffers until reduce"}
    late = _simulate(graph, plan, framework_spec=spec)
    assert early.framework_profile["audit"]["evidence"]["pre_backward"]["status"] == "source_verified"
    assert late.framework_profile["audit"]["assumptions"]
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
    result = _simulate(graph, plan, framework_spec=spec)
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
        _simulate(graph, plan, framework_spec=spec)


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
        _simulate(graph, plan, framework_spec=spec)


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
    assert profile["audit"]["purpose"] == "prediction"
    assert profile["framework_spec"]["rules"]["post_backward"]
    assert len(profile["audit"]["spec_sha256"]) == 64
    seal = json.loads((tmp_path / "seal.json").read_text(encoding="utf-8"))
    assert seal["framework_spec_sha256"] == profile["audit"]["spec_sha256"]


def test_program_publish_retains_separate_param_grad_copy(example):
    graph, plan, _ = example
    base_plan = replace(
        plan,
        sharding_strategy="ddp",
        fsdp_size=1,
        world_size=1,
        optimizer="adamw_foreach",
        runtime_spec={
            "persistent_grad_buffer": True,
            "separate_param_grad_copy": False,
        },
    )
    ddp_rules = {
        "prefetch_forward": [],
        "pre_forward": [{"action": "bind", "name": "resident"}],
        "post_forward": [],
        "prefetch_backward": [],
        "pre_backward": [{"action": "bind", "name": "resident"}],
        "post_backward": [{"action": "publish", "name": "full_grad", "when": "has_grad"}],
        "final_callback": [],
        "before_optimizer": [],
        "after_optimizer": [],
    }

    def make_spec(p):
        data = {
            "schema_version": "mempred-framework-v1",
            "framework": "DDPTest",
            "version": "1.0",
            "plan_sha256": __import__("mempred.framework_spec", fromlist=["_digest"])._digest(p.to_dict()),
            "files": {},
            "evidence": {
                k: {"status": "assumed", "note": "synthetic test"}
                for k in (
                    "placement", "schedule", "offload", "optimizer",
                    *ddp_rules.keys(),
                )
            },
            "rules": ddp_rules,
        }
        return FrameworkSpec(data, Path.cwd())

    no_copy = _simulate(graph, base_plan, framework_spec=make_spec(base_plan))
    copy_plan = replace(
        base_plan,
        runtime_spec={
            "persistent_grad_buffer": True,
            "separate_param_grad_copy": True,
        },
    )
    with_copy = _simulate(graph, copy_plan, framework_spec=make_spec(copy_plan))
    expected_grad_bytes = 128 * 128 * 2
    assert (
        with_copy.phase_peaks["step2:optimizer"]["peak_bytes"]
        - no_copy.phase_peaks["step2:optimizer"]["peak_bytes"]
        == expected_grad_bytes
    )
    assert with_copy.steady_peak["phase"] == "optimizer"
    assert with_copy.event_table[-1]["after_bytes"] == with_copy.static_ledger.resident_steady_bytes


def test_phase_release_keeps_storage_but_permits_rebinding(example):
    graph, plan, spec = example
    rules = spec.data["rules"]["pre_forward"]
    rules[3]["until"] = "phase_end"
    rules.extend([dict(rules[0]), {"action": "release", "name": "packed"}])
    spec.data["evidence"]["pre_forward"] = {"status": "assumed", "note": "reuse name"}
    result = run_prediction(graph, plan, framework_spec=spec)
    drops = [r for r in result.event_table if r["op"] == "phase.drop_references"]
    assert drops and all(r["free_bytes"] == 128 * 128 * 2 for r in drops)
    assert result.event_table[-1]["after_bytes"] == result.static_ledger.resident_steady_bytes


def test_callback_retains_storage_after_last_named_alias(example):
    graph, plan, spec = example
    base = run_prediction(graph, plan, framework_spec=spec)
    check = next(r for r in base.framework_profile["audit"]["release_impact"]
                 if r["rule_phase"] == "pre_backward" and r["storage"] == "packed"
                 and r["mutation"] == "defer_to_final_callback")
    events = spec.data["rules"]["pre_backward"]
    events[3]["until"] = "final_callback"
    events.insert(3, {"action": "alias", "source": "packed", "name": "other"})
    events.insert(5, {"action": "release", "name": "other"})
    spec.data["evidence"]["pre_backward"] = {"status": "assumed", "note": "async reference"}
    delayed = run_prediction(graph, plan, framework_spec=spec)
    callbacks = [r for r in delayed.event_table if r["op"] == "callback.drop_references"]
    assert callbacks and all(r["free_bytes"] == 128 * 128 * 2 for r in callbacks)
    assert delayed.steady_peak["peak_bytes"] - base.steady_peak["peak_bytes"] == check["delta_bytes"] > 0
    assert delayed.event_table[-1]["after_bytes"] == base.event_table[-1]["after_bytes"]


def test_shared_gradient_storage_tracks_add_implementation():
    b = ModelGraphBuilder("tied")
    w = b.add_param("w", "tied", (64, 64))
    x = b.add_input("x", (2, 64), requires_grad=True)
    with b.block("tied", wrap_unit="tied", inputs=(x,)):
        h = b.linear(x, w, id="proj1")
        y = b.linear(h, w, id="proj2")
    with b.block("loss", inputs=(y,), is_loss_block=True):
        b.square_mean_loss(y)
    graph = b.build()
    plan = TrainingPlan(framework_profile="pytorch_2.x_single", sharding_strategy="none")
    result = _simulate(graph, plan)
    tied_rows = [r for r in result.event_table if "grad.accumulate_tied.w" in r["op"]]
    assert tied_rows
    max_full_grad = max(r["by_category_bytes"].get("full_grad", 0) for r in tied_rows)
    assert max_full_grad == 3 * (64 * 64 * 2)
    assert any("out-of-place addition" in item for item in result.unknown_items)
    inplace = _simulate(graph, replace(plan, backend={"tied_grad_add": "inplace"}))
    rows = [r for r in inplace.event_table if "grad.accumulate_tied.w" in r["op"]]
    assert max(r["by_category_bytes"]["full_grad"] for r in rows) == 2 * 64 * 64 * 2
    assert result.event_table[-1]["after_bytes"] == inplace.event_table[-1]["after_bytes"]


def test_if_live_and_empty_wrap_units_validation(example):
    from mempred.framework_spec import _check_event
    from mempred.frameworks import build_wrap_units
    from mempred.static_model import compute_static_ledger

    with pytest.raises(ValueError, match="non-empty storage name string"):
        _check_event("pre_backward", {"action": "allocate", "name": "tmp", "bytes": "16", "category": "workspace", "dtype": "uint8", "if_live": True})
    with pytest.raises(ValueError, match="non-empty storage name string"):
        _check_event("pre_backward", {"action": "allocate", "name": "tmp", "bytes": "16", "category": "workspace", "dtype": "uint8", "if_absent": False})

    graph, plan, _ = example
    bad_plan = replace(plan, wrap_units=("model.layers.{*}",))
    ledger = compute_static_ledger(graph.manifest, bad_plan)
    with pytest.raises(ValueError, match="matched 0 manifest module groups"):
        build_wrap_units(graph.manifest, bad_plan, ledger)


def test_symbolic_op_attrs_resolved_in_ir():
    from mempred.ir import ModelGraphSpec

    raw = {
        "schema_version": "mempred-graph-v2",
        "dims": {"B": 1, "S": 4, "H": 16, "I": 32, "NH": 4, "KV_H": 2},
        "manifest": {
            "name": "sym_attrs",
            "parameters": [
                {"name": "w", "module_group": "blk", "shape": ["2*I", "H"], "dtype": "bf16"},
            ],
            "buffers": [],
        },
        "inputs": [{"name": "x", "shape": ["B", "S", "H"], "dtype": "bf16", "requires_grad": True}],
        "blocks": [
            {
                "name": "blk",
                "wrap_unit": "blk",
                "inputs": ["x"],
                "outputs": ["s"],
                "ops": [
                    {"id": "gmm", "op": "grouped_matmul", "inputs": ["x"], "params": ["w"], "attrs": {"out_dim": "2*I"}, "outputs": ["y"]},
                    {"id": "sl", "op": "slice", "inputs": ["y"], "attrs": {"dim": 2, "start": "I-I", "end": "2*I"}, "outputs": ["s"]},
                ],
            }
        ],
    }
    graph = ModelGraphSpec.from_dict(raw)
    ops = graph.blocks[0].ops
    assert ops[0].attrs["out_dim"] == 64
    assert ops[1].attrs["start"] == 0
    assert ops[1].attrs["end"] == 64


def test_check_release_sensitivity_and_cli(tmp_path, example):
    from mempred import check_release_sensitivity

    graph, plan, spec = example
    rep = check_release_sensitivity(graph, plan, spec, warn_threshold_pct=5.0)
    assert rep["mode"] == "release_sensitivity"
    assert rep["high_risk_count"] >= 1
    flagged = [c for c in rep["checks"] if c.get("high_risk")]
    assert any(c["storage"] in ("packed", "weight", "full_grad") and "audit_prompt" in c for c in flagged)

    # End-of-phase release (after all allocations in post_forward) has no following allocate -> not flagged
    end_only_checks = [c for c in rep["checks"] if c["rule_phase"] == "post_forward" and c.get("high_risk")]
    assert not end_only_checks

    graph_path = tmp_path / "graph.json"
    plan_path = tmp_path / "plan.json"
    spec_path = tmp_path / "spec.json"
    out_path = tmp_path / "release_check.json"
    graph_path.write_text(json.dumps(graph.to_dict()), encoding="utf-8")
    plan_data = json.loads((EX / "demo_plan.json").read_text(encoding="utf-8"))
    plan_path.write_text(json.dumps(plan_data), encoding="utf-8")
    spec_path.write_text(json.dumps(spec.data), encoding="utf-8")
    assert main([
        "sensitivity", "--check-releases",
        "--model-graph", str(graph_path),
        "--plan", str(plan_path),
        "--framework-spec", str(spec_path),
        "--evidence-root", str(EX),
        "--out", str(out_path),
    ]) == 0
    cli_rep = json.loads(out_path.read_text(encoding="utf-8"))
    assert cli_rep["mode"] == "release_sensitivity"
    assert cli_rep["high_risk_count"] == rep["high_risk_count"]


def test_early_release_ast_gate_and_skip_guard_warnings(tmp_path):
    plan = TrainingPlan.from_json(EX / "demo_plan.json")
    py_no_free = (
        "def post_bwd(x):\n"
        "    if not is_root and world_size > 1:\n"
        "        y = reduce_scatter(x)\n"
        "        return y\n"
        "    return x\n"
    )
    py_with_del = (
        "def post_bwd(x):\n"
        "    del x\n"
        "    y = reduce_scatter()\n"
        "    return y\n"
    )
    (tmp_path / "trainer.py").write_text(py_no_free, encoding="utf-8")
    draft = inspect_framework(plan, tmp_path, ["trainer.py"])
    draft.update(framework="TestGate", version="1.0")
    for k in draft["evidence"]:
        draft["evidence"][k] = {"status": "assumed", "note": "synthetic"}
    draft["evidence"]["post_backward"] = {
        "status": "source_verified", "file": "trainer.py", "lines": [1, 5], "note": "post_bwd"
    }
    # Early release before allocate without explicit dealloc in cited lines -> rejected!
    draft["rules"]["post_backward"] = [
        {"action": "release", "name": "weight"},
        {"action": "allocate", "name": "shard", "bytes": "grad_shard_bytes", "category": "grad_shard", "dtype": "grad"},
    ]
    with pytest.raises(ValueError, match="early release before allocate"):
        FrameworkSpec(draft, tmp_path).bind_review(plan)

    # End-of-phase release (after allocate) -> accepted AND emits skip-guard warning for wildcard unit='*'
    draft["rules"]["post_backward"] = [
        {"action": "allocate", "name": "shard", "bytes": "grad_shard_bytes", "category": "grad_shard", "dtype": "grad"},
        {"action": "release", "name": "weight"},
    ]
    bound = FrameworkSpec(draft, tmp_path).bind_review(plan)
    audit = bound.audit(plan)
    assert any("conditional guard" in w and "is_root" in w for w in audit["warnings"])

    # Unit-scoped release suppresses wildcard warning; explicit del allows early release
    (tmp_path / "trainer_del.py").write_text(py_with_del, encoding="utf-8")
    draft2 = inspect_framework(plan, tmp_path, ["trainer_del.py"])
    draft2.update(framework="TestGate", version="1.0")
    for k in draft2["evidence"]:
        draft2["evidence"][k] = {"status": "assumed", "note": "synthetic"}
    draft2["evidence"]["post_backward"] = {
        "status": "source_verified", "file": "trainer_del.py", "lines": [1, 4], "note": "explicit del"
    }
    draft2["rules"]["post_backward"] = [
        {"action": "release", "name": "weight", "unit": "layer.*"},
        {"action": "allocate", "name": "shard", "bytes": "grad_shard_bytes", "category": "grad_shard", "dtype": "grad"},
    ]
    bound2 = FrameworkSpec(draft2, tmp_path).bind_review(plan)
    assert bound2.audit(plan)["warnings"] == []


def test_framework_spec_supports_1f1b_and_fill_drain_pp(tmp_path):
    from mempred.framework_spec import _digest

    b = ModelGraphBuilder("pp_prog")
    w0 = b.add_param("u0.weight", "u0", (128, 128))
    w1 = b.add_param("u1.weight", "u1", (128, 128))
    x = b.add_input("x", (1024, 128), requires_grad=True)
    with b.block("u0", wrap_unit="u0", inputs=(x,), pp_stage_group="u0"):
        h = b.linear(x, w0, id="l0")
    with b.block("u1", wrap_unit="u1", inputs=(h,), pp_stage_group="u1"):
        y = b.linear(h, w1, id="l1")
    with b.block("loss", inputs=(y,), is_loss_block=True, pp_stage_group="u1"):
        b.square_mean_loss(y)
    graph = b.build()

    rules = {
        "prefetch_forward": [],
        "pre_forward": [{"action": "bind", "name": "resident"}],
        "post_forward": [],
        "prefetch_backward": [],
        "pre_backward": [{"action": "bind", "name": "resident"}],
        "post_backward": [{"action": "publish", "name": "full_grad", "when": "has_grad"}],
        "final_callback": [],
        "before_optimizer": [],
        "after_optimizer": [],
    }
    plan_s0 = TrainingPlan(
        framework_profile="custom:pp_test",
        sharding_strategy="none",
        world_size=2,
        fsdp_size=1,
        pp_size=2,
        pp_stage=0,
        pp_schedule="1f1b",
        pp_stage_groups={0: ("u0",), 1: ("u1",)},
        grad_accum_steps=4,
        optimizer="adamw_fused",
        runtime_spec={"persistent_grad_buffer": True, "optimizer_temp_mode": "fused_0x"},
    )
    spec_data = {
        "schema_version": "mempred-framework-v1",
        "framework": "PPTest",
        "version": "1.0",
        "plan_sha256": _digest(plan_s0.to_dict()),
        "files": {},
        "evidence": {
            k: {"status": "assumed", "note": "synthetic pp test"}
            for k in ("placement", "schedule", "offload", "optimizer", *rules.keys())
        },
        "rules": rules,
    }
    res_s0_ga4 = _simulate(graph, plan_s0, framework_spec=FrameworkSpec(spec_data, tmp_path))

    plan_s0_ga1 = replace(plan_s0, grad_accum_steps=1)
    spec_data_ga1 = {**spec_data, "plan_sha256": _digest(plan_s0_ga1.to_dict())}
    res_s0_ga1 = _simulate(graph, plan_s0_ga1, framework_spec=FrameworkSpec(spec_data_ga1, tmp_path))

    plan_s1_ga4 = replace(plan_s0, pp_stage=1)
    spec_data_s1 = {**spec_data, "plan_sha256": _digest(plan_s1_ga4.to_dict())}
    res_s1_ga4 = _simulate(graph, plan_s1_ga4, framework_spec=FrameworkSpec(spec_data_s1, tmp_path))

    plan_fd = replace(plan_s0, pp_schedule="fill_drain", grad_accum_steps=3)
    spec_data_fd = {**spec_data, "plan_sha256": _digest(plan_fd.to_dict())}
    res_fd = _simulate(graph, plan_fd, framework_spec=FrameworkSpec(spec_data_fd, tmp_path))

    # 1F1B stage 0 holds 2 in-flight microbatches when ga=4 vs 1 when ga=1
    assert res_s0_ga4.steady_peak["peak_bytes"] > res_s0_ga1.steady_peak["peak_bytes"]
    # 1F1B last stage (pp_stage=1) holds 0 warmup forwards (no extra microbatch activation buildup)
    assert res_s0_ga4.event_table[-1]["after_bytes"] == res_s0_ga4.static_ledger.resident_steady_bytes
    assert res_s1_ga4.event_table[-1]["after_bytes"] == res_s1_ga4.static_ledger.resident_steady_bytes
    assert res_fd.steady_peak["peak_bytes"] > res_s0_ga4.steady_peak["peak_bytes"]
    assert res_fd.event_table[-1]["after_bytes"] == res_fd.static_ledger.resident_steady_bytes


def test_implicit_out_of_place_ast_warning_and_embedding_accum_warning(tmp_path):
    plan = TrainingPlan.from_json(EX / "demo_plan.json")
    py_implicit = (
        "def reduce_fn(reduce_scatter_input, reduce_output, gradient_divide_factor, x, offset, numel, arr, i):\n"
        "    idx = offset + numel\n"
        "    v = arr[i + 1]\n"
        "    reduce_output.copy_(reduce_scatter_input / gradient_divide_factor)\n"
        "    casted = x.to(torch.bfloat16)\n"
        "    return idx, v, casted\n"
    )
    (tmp_path / "coll.py").write_text(py_implicit, encoding="utf-8")
    draft = inspect_framework(plan, tmp_path, ["coll.py"])
    draft.update(framework="ImplicitTest", version="1.0")
    for k in draft["evidence"]:
        draft["evidence"][k] = {"status": "assumed", "note": "synthetic"}
    draft["evidence"]["post_backward"] = {
        "status": "source_verified", "file": "coll.py", "lines": [1, 6], "note": "reduce_fn"
    }
    draft["rules"]["post_backward"] = [{"action": "publish", "name": "full_grad", "when": "has_grad"}]
    bound = FrameworkSpec(draft, tmp_path).bind_review(plan)
    audit = bound.audit(plan)
    warn_text = "\n".join(audit["warnings"])
    assert "out-of-place tensor op/cast" in warn_text
    assert "reduce_scatter_input / gradient_divide_factor" in warn_text
    assert "x.to(torch.bfloat16)" in warn_text
    assert "offset + numel" not in warn_text
    assert "arr[i + 1]" not in warn_text

    # Low-precision embedding without explicit backward_accum_dtype triggers warning, clearing when set
    b_un = ModelGraphBuilder("emb_warn")
    b_un.add_param("emb.weight", "emb", (64, 32))
    ids_un = b_un.add_input("ids", (2, 8), dtype="int64")
    with b_un.block("emb", wrap_unit="emb", inputs=(ids_un,)):
        h_un = b_un.embedding(ids_un, "emb.weight", id="emb_un")
    with b_un.block("loss", inputs=(h_un,), is_loss_block=True):
        b_un.square_mean_loss(h_un)
    g_un = b_un.build()

    p_bf16 = replace(plan, framework_profile="custom:pp_test", compute_dtype="bf16", sharding_strategy="none", world_size=1, fsdp_size=1)
    emb_rules = {
        "prefetch_forward": [],
        "pre_forward": [{"action": "bind", "name": "resident"}],
        "post_forward": [],
        "prefetch_backward": [],
        "pre_backward": [{"action": "bind", "name": "resident"}],
        "post_backward": [{"action": "publish", "name": "full_grad", "when": "has_grad"}],
        "final_callback": [],
        "before_optimizer": [],
        "after_optimizer": [],
    }
    from mempred.framework_spec import _digest
    emb_spec = FrameworkSpec({
        "schema_version": "mempred-framework-v1",
        "framework": "EmbTest",
        "version": "1.0",
        "plan_sha256": _digest(p_bf16.to_dict()),
        "files": {},
        "evidence": {k: {"status": "assumed", "note": "synthetic"} for k in ("placement", "schedule", "offload", "optimizer", *emb_rules.keys())},
        "rules": emb_rules,
    }, tmp_path)

    res_un = _simulate(g_un, p_bf16, framework_spec=emb_spec)
    assert any("backward_accum_dtype" in w for w in res_un.framework_profile["audit"].get("warnings", []))
    assert any("backward_accum_dtype" in u for u in res_un.unknown_items)

    g_ok_dict = g_un.to_dict()
    g_ok_dict["blocks"][0]["ops"][0]["attrs"] = {"backward_accum_dtype": "none"}
    from mempred.ir import ModelGraphSpec
    res_ok = _simulate(ModelGraphSpec.from_dict(g_ok_dict), p_bf16, framework_spec=emb_spec)
    assert not any("backward_accum_dtype" in w for w in res_ok.framework_profile["audit"].get("warnings", []))
