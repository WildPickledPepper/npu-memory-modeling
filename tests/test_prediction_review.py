"""Offline tests for evidence coverage, backend dispatch and peak sensitivity."""
from dataclasses import replace
import json

import pytest

from mempred import ModelGraphBuilder, TrainingPlan, run_prediction
from mempred.backend import BackendAllocations, embedding_rule
from mempred.cli import main


DEVICE = dict(hardware="910B2", cann="9.3.0", torch_npu="2.10.0.post7", dispatch="aclnn")


def model():
    b = ModelGraphBuilder("tiny")
    b.add_param("table", "net", (64, 32))
    b.add_param("weight", "net", (16, 32))
    ids = b.add_input("ids", (2, 8), dtype="int64")
    with b.block("net", wrap_unit="net", inputs=(ids,)):
        y = b.embedding(ids, "table", id="lookup")
        z = b.linear(y, "weight", id="project")
    with b.block("loss", inputs=(z,), is_loss_block=True):
        b.square_mean_loss(z)
    graph = b.build()
    for node in graph.blocks[0].ops:
        node.attrs["layout"] = "ND"
    return graph, TrainingPlan(framework_profile="pytorch_2.x_single", sharding_strategy="none")


def test_case_predict_discovers_helpers_and_uses_environment(tmp_path):
    graph, plan = model()
    graph.to_json(tmp_path / "graph.json")
    for path, payload in {
        "cases.json": [{"id": 1, "resolved_config_path": "args.json", "train_script_path": "train.py",
                        "framework_source_paths": ["pkg/runtime.py"]}],
        "args.json": {"env_profile": "a", "dispatch": "aclnn"},
        "env.json": {"a": DEVICE}, "plan.json": {"framework_profile": plan.framework_profile, "sharding_strategy": "none"},
    }.items():
        (tmp_path / path).write_text(json.dumps(payload))
    (tmp_path / "train.py").write_text("def train():\n    runner.train()\n")
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg/runtime.py").write_text(
        "from .helper import scale\ndef _post_backward(x,y):\n    scale(x,y)\n")
    helper = tmp_path / "pkg/helper.py"
    helper.write_text("raise RuntimeError()\ndef scale(x,y):\n    y.copy_(x / 2)\n    x.record_stream(s)\n")
    assert main(["predict", "--case-index", "cases.json", "--case-id", "1", "--env-profiles", "env.json",
                 "--plan", str(tmp_path / "plan.json"), "--model-graph", str(tmp_path / "graph.json"),
                 "--evidence-root", str(tmp_path), "--out", str(tmp_path / "out")]) == 0
    profile = json.loads((tmp_path / "out/prediction_summary.json").read_bytes())["framework_profile"]
    audit = profile["audit"]
    info = audit["source_analysis"]
    assert info["coverage"]["post_backward"]["followed_functions"] == 1
    assert info["coverage"]["post_backward"]["status"] == "candidate_only"
    assert not info["coverage"]["post_backward"]["roots"]
    assert info["lifetime_sites"][0]["action"] == "synchronization"
    assert info["copy_temporaries"][0]["file"] == "pkg/helper.py"
    assert any(r["kind"] == "source" for r in audit["review_queue"])
    assert audit["backend"] == DEVICE
    assert next(x for x in audit["peak_impact"] if x.get("rule"))["bytes"] == 64 * 32 * 4
    assert profile["facts"]["local_imports"] == ["pkg/helper.py"]
    helper.write_text("pass")
    with pytest.raises(ValueError, match="changed"):
        run_prediction(graph, plan, facts=profile["facts"], evidence_root=tmp_path)


@pytest.mark.parametrize("version", ["9.2.0", "9.3.0"])
def test_conditional_cast_boundaries(version):
    device = dict(DEVICE, cann=version)
    shape = (50688, 1024)  # Together with 512 indices exactly 100 MiB.
    assert embedding_rule(device, 512, shape, False)["dtype"] == "none"
    assert embedding_rule(device, 512, (50687, 1024), False)["dtype"] == "fp32"
    assert embedding_rule(device, 511, (100000, 1024), False)["dtype"] == "fp32"
    assert embedding_rule(device, 512, shape, True)["dtype"] == "fp32"
    assert embedding_rule(dict(device, hardware="950PR"), 1, shape, False)["dtype"] == "none"
    for patch in (dict(hardware="A6"), dict(cann="9.3.1"), dict(dispatch="acl_op")):
        assert embedding_rule(dict(device, **patch), 1, shape, False) is None


def test_workspace_total_replaces_fallback_and_is_not_portable():
    graph, plan = model()
    plan = replace(plan, backend=DEVICE, op_workspace_bytes=512)
    baseline = run_prediction(graph, plan)
    sites = baseline.framework_profile["audit"]["peak_impact"]
    records = [dict(signature=r["signature"], bytes=100000, source="synthetic fixture") for r in sites]
    assert len(records) == 3
    for record in records:
        backend = dict(DEVICE, workspaces=[record])
        result = run_prediction(graph, replace(plan, backend=backend))
        hit = next(r for r in sites if r["signature"] == record["signature"])
        impact = next(r for r in result.framework_profile["audit"]["peak_impact"] if r["signature"] == record["signature"])
        assert impact["signature"]["arch"] == "DAV_2201"
        assert impact["alternative_bytes"] == hit["bytes"]
        for window in ("steady", "cold"):
            expected = getattr(baseline, window + "_peak")["peak_bytes"] - getattr(result, window + "_peak")["peak_bytes"]
            assert impact["windows"][window]["peak_delta_bytes"] == expected
        for i in hit["events"]:
            row = result.event_table[i]
            assert row["alloc_bytes"] - baseline.event_table[i]["alloc_bytes"] == 100000 - hit["bytes"]
            assert row["after_bytes"] == baseline.event_table[i]["after_bytes"]
        other = run_prediction(graph, replace(plan, backend=dict(backend, torch_npu="2.11")))
        assert other.steady_peak == baseline.steady_peak
        assert any("Unmatched workspace" in note for note in other.unknown_items)
    graph.blocks[0].ops[0].attrs["backward_accum_dtype"] = "none"
    with pytest.raises(ValueError, match="conflicts with selected CANN"):
        run_prediction(graph, plan)


def test_large_temporary_far_from_peak_and_competing_peak():
    sites = BackendAllocations({})
    rows = [dict(step=step, peak_bytes=n) for step, n in ((1, 1000), (1, 200), (2, 700), (2, 690))]
    sites.record("far", 1, 0, 790, "synthetic")
    sites.record("near", 2, 100, 0, "synthetic")
    near, far = sites.impact(rows)
    assert near["window"] == "steady" and near["peak_delta_bytes"] == -10
    assert far["peak_delta_bytes"] == 0 and far["headroom_bytes"] == 800


def test_grouped_workspace_total_includes_transpose():
    graph, plan = model()
    raw = graph.to_dict()
    raw["blocks"][0]["ops"][1].update(op="grouped_matmul",
                                      attrs={"layout": "ND", "transpose_weight_in_backward": True})
    graph = type(graph).from_dict(raw)
    base = run_prediction(graph, replace(plan, backend=DEVICE))
    hit = next(x for x in base.framework_profile["audit"]["peak_impact"]
               if x["name"] == "project.backward.op_workspace")
    row = dict(signature=hit["signature"], bytes=8192, source="synthetic total")
    replay = run_prediction(graph, replace(plan, backend=dict(DEVICE, workspaces=[row])))
    matched = next(r for r in replay.framework_profile["audit"]["peak_impact"] if r["name"] == hit["name"])
    assert matched["alternative_bytes"] == 16 * 32 * 2
    for i in hit["events"]:
        assert replay.event_table[i]["alloc_bytes"] - base.event_table[i]["alloc_bytes"] == 8192 - 16 * 32 * 2


def test_matmul_workspace_queries_follow_backward_lifetimes():
    from mempred.matmul_workspace import linear_backward_workspace
    graph, plan = model()
    before = run_prediction(graph, plan, hardware_profile=DEVICE)
    site = next(v for v in before.framework_profile["audit"]["peak_impact"]
                if v["name"] == "project.backward.op_workspace")
    calls = []

    def query(a, b, transpose, dtype, math_type):
        calls.append((a, b, transpose, dtype, math_type))
        return 4096 if transpose else 512

    sig = site["signature"]
    record = linear_backward_workspace(sig, query, math_type=0)
    assert calls == [([16, 32], [16, 16], True, "bf16", 0), ([2, 8, 16], [16, 32], False, "bf16", 0)]
    assert record["bytes"] == 4096 - 2 * 8 * 32 * 2
    after = run_prediction(graph, plan, hardware_profile=dict(DEVICE, workspaces=[record]))
    for event in site["events"]:
        a, b = before.event_table[event], after.event_table[event]
        assert b["peak_bytes"] - a["peak_bytes"] == record["bytes"]
        assert a["after_bytes"] == b["after_bytes"]
    assert linear_backward_workspace(dict(sig, input_grad=False), query, math_type=0)["bytes"] == 4096
    for patch in (dict(layout="unspecified"), dict(cann=None), dict(dispatch="acl_op")):
        with pytest.raises(ValueError):
            linear_backward_workspace(dict(sig, **patch), query, math_type=0)


def test_batch_aclnn_metadata_replay_and_misses(tmp_path, monkeypatch):
    from subprocess import CompletedProcess
    from mempred.matmul_workspace import query_profile
    graph, plan = model()
    graph.blocks[0].ops[1].attrs.clear()
    env = dict(DEVICE, linear_layout="ND")
    base = run_prediction(graph, plan, hardware_profile=env)
    summary = dict(framework_profile=base.framework_profile)
    sites = summary["framework_profile"]["audit"]["peak_impact"]
    sites.extend([dict(i, signature=dict(i["signature"], node="another_layer")) for i in sites
                  if i.get("signature", {}).get("op") == "linear"])
    sizes = {"bf16 0 2 16 32 2 8 32": 1024, "bf16 0 1 16 16 16 32": 4096,
             "bf16 0 0 16 32 2 8 16": 512}

    def probe(args, **kw):
        assert args[1:] == ["3", "--batch"]
        requests = kw["input"].splitlines()
        assert sorted(requests) == sorted(sizes)
        return CompletedProcess(args, 0, "".join(f"{sizes[key]}\n" for key in requests), "")

    monkeypatch.setattr("subprocess.run", probe)
    (tmp_path/"summary.json").write_text(json.dumps(summary))
    assert main(["query-matmul-workspace", "--all-linear", "--device", "3", "--math-type", "0",
                 "--query-tool", __file__, "--summary", str(tmp_path/"summary.json"),
                 "--out", str(tmp_path/"profile.json")]) == 0
    profile = json.loads((tmp_path/"profile.json").read_bytes())
    assert profile["aclnn_matmul"]["queries"] == sizes
    replay = run_prediction(graph, plan, hardware_profile=profile)
    for site in replay.framework_profile["audit"]["peak_impact"]:
        if site["signature"]["node"] == "project":
            assert site["bytes"] == (3072 if site["signature"]["phase"] == "backward" else 1024)
            for i in site["events"]:
                assert replay.event_table[i]["peak_bytes"] == base.event_table[i]["peak_bytes"] + site["bytes"]
                assert replay.event_table[i]["after_bytes"] == base.event_table[i]["after_bytes"]
    for update in (dict(hardware="910B4"), dict(cann="9.2.1"), dict(cube_math_type=1)):
        with pytest.raises(ValueError, match="environment mismatch"):
            replace(plan, backend=dict(profile, **update))
    profile["aclnn_matmul"]["queries"].pop("bf16 0 0 16 32 2 8 16")
    partial = run_prediction(graph, plan, hardware_profile=profile)
    assert next(s for s in partial.framework_profile["audit"]["peak_impact"]
                if s["name"] == "project.backward.op_workspace")["review"] == "unbounded"
    monkeypatch.setattr("subprocess.run", lambda *a, **kw: CompletedProcess([], 0, "4\n", ""))
    with pytest.raises(ValueError, match="Invalid CANN batch"):
        query_profile(summary, __file__, 3, 0)


def test_incomplete_workspace_and_custom_runtime_are_disclosed():
    graph, plan = model()
    graph.blocks[0].ops[0].attrs.pop("layout")
    plan = replace(plan, framework_profile="custom:legacy", runtime_spec=plan.resolved_runtime_spec(), backend=DEVICE)
    result = run_prediction(graph, plan)
    audit = result.framework_profile["audit"]
    assert any("FSDP2Runtime" in msg for msg in audit["assumptions"])
    row = next(r for r in audit["peak_impact"] if r["signature"]["node"] == "lookup")
    assert row["missing_signature_fields"] == ["layout"]


def test_cli_microbatches_fill_missing_plan_and_preserve_explicit_choice(tmp_path):
    graph, _ = model()
    graph.to_json(tmp_path / "graph.json")
    config = {"world_size": 4, "fsdp_size": 4, "args": ["--global-batch-size", "16", "--micro-batch-size", "2"]}
    (tmp_path / "train.json").write_text(json.dumps(config))
    for explicit in (None, 1, 2):
        plan = {"framework_profile": "pytorch_2.10_fsdp2"}
        if explicit is not None:
            plan["grad_accum_steps"] = explicit
        (tmp_path / "plan.json").write_text(json.dumps(plan))
        out = tmp_path / str(explicit)
        assert main(["predict", "--plan", str(tmp_path / "plan.json"), "--model-graph", str(tmp_path / "graph.json"),
                     "--config", "train.json", "--evidence-root", str(tmp_path), "--out", str(out)]) == 0
        report = json.loads((out / "prediction_summary.json").read_bytes())
        assert report["plan_summary"]["grad_accum_steps"] == (explicit or 2)
        audit = report["framework_profile"]["audit"]
        assert any("CLI implies 2" in note for note in audit["assumptions"])
        if explicit == 1:
            assert any(r["name"] == "grad_accum_steps=2" for r in audit["plan_impact"])
