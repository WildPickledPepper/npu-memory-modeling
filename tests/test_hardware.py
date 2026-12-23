"""Hardware identity, operator evidence and memory budgets shared by prediction and search."""
from dataclasses import replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from mempred import (ModelGraphBuilder, TrainingPlan, extract_facts, hardware_capabilities,
                     predict, prepare_prediction_context, run_prediction, search_configurations)
from mempred.backend import embedding_rule
from mempred.cli import main


PROFILE = dict(hardware="A3", cann="9.2.0", torch_npu="2.10.0.post7", dispatch="aclnn")
SINGLE = TrainingPlan(framework_profile="pytorch_2.x_single", sharding_strategy="none")


def attention(dim=16):
    b = ModelGraphBuilder("attention")
    q, k, v = [b.add_input(x, (1, 2, 8, dim), requires_grad=True) for x in "qkv"]
    with b.block("attn", inputs=(q, k, v)):
        z = b.flash_attention(q, k, v, id="fa")
    with b.block("loss", inputs=(z,), is_loss_block=True):
        b.square_mean_loss(z)
    return b.build()


@pytest.mark.parametrize("name,family,arch", [
    ("Atlas A2", "A2", "DAV_2201"), ("Ascend910B4", "A2", "DAV_2201"),
    ("Atlas 800T A3", "A3", "DAV_2201"), ("Ascend910_9381", "A3", "DAV_2201"),
    ("950PR", "950", "regbase"), ("Ascend950DT_9501", "950", "regbase"),
    ("other", None, None), ("Atlas 200I A2", None, None),
])
def test_mapping_and_no_cross_device_guess(name, family, arch):
    record = hardware_capabilities(name)
    assert (record["family"], record["arch"]) == (family, arch)
    assert record["device_capacity_bytes"] is None
    rule = embedding_rule(dict(PROFILE, hardware=name), 16, (64000, 1024), False)
    if family:
        assert rule["dtype"] == ("none" if family == "950" else "fp32")
        assert rule["revision"] == record["embedding_backward"]["9.2.0"]["revision"]
    else:
        assert not rule and not record["embedding_backward"]
    assert embedding_rule({"hardware": name}, 16, (64000, 1024), False) is None


def test_explicit_attention_rule_changes_only_active_path():
    graph = attention()
    base = run_prediction(graph, SINGLE, hardware_profile=PROFILE)
    cfg = dict(PROFILE, flash_attention_api="aclnnFlashAttentionScore")
    result = run_prediction(graph, SINGLE, hardware_profile=cfg)
    assert result.steady_peak["peak_bytes"] - base.steady_peak["peak_bytes"] == 1 * 2 * 8 * (16 - 1) * 4
    missing = predict(prepare_prediction_context(graph, SINGLE, hardware_profile=dict(cfg, cann="future")))
    assert missing["status"] == "unresolved" and missing["peak_bytes"] is None
    with pytest.raises(ValueError, match="attention shape"):
        run_prediction(attention(769), SINGLE, hardware_profile=cfg)
    with pytest.raises(ValueError, match="disables flash"):
        run_prediction(graph, SINGLE, hardware_profile=dict(cfg, operator_support={"flash_attention": False}))


def test_external_memory_does_not_change_logical_peak():
    graph = attention()
    baseline = predict(prepare_prediction_context(graph, SINGLE, hardware_profile=PROFILE))
    peak = baseline["peak_bytes"]
    margin = 4000
    hccl = (50 + 200) * 2 * 1024**2
    cfg = dict(PROFILE, device_capacity_bytes=peak + hccl + margin,
               safety_margin_bytes=margin, hccl_buffers_mib=[50, 200])
    ctx = prepare_prediction_context(graph, SINGLE, hardware_profile=cfg)
    result = predict(ctx)
    assert result["rank_peaks"] == baseline["rank_peaks"] and result["allocated_headroom_bytes"] == 0
    report = search_configurations(ctx, space={}, capacity_bytes=peak + 1)
    assert report["best"]["peak_bytes"] == report["capacity_bytes"] == peak
    assert report["hardware"]["budget"]["hccl_buffer_bytes"] == hccl
    limited = search_configurations(ctx, space={}, capacity_bytes=peak - 1)
    assert limited["best"] is None and limited["minimum_evaluated_peak_bytes"] == peak
    small = dict(cfg, device_capacity_bytes=peak + hccl + margin - 1)
    assert search_configurations(graph, SINGLE, hardware_profile=small, space={})["best"] is None
    with pytest.raises(ValueError, match="same workload"):
        search_configurations(graph, SINGLE, space={}, hardware_profile=small, resume_from=report)
    with pytest.raises(ValueError, match="leave no allocated"):
        replace(SINGLE, backend=dict(cfg, device_capacity_bytes=hccl))


def test_workspace_is_not_shared_between_products_with_the_same_architecture():
    graph = attention()
    graph.blocks[0].ops[0].attrs["layout"] = "BNSD"
    profile = dict(PROFILE, flash_attention_api="aclnnFlashAttentionScore")
    original = run_prediction(graph, SINGLE, hardware_profile=profile)
    sites = original.framework_profile["audit"]["peak_impact"]
    site = next(s for s in sites if s["name"] == "fa.backward.op_workspace")
    record = {"signature": site["signature"], "bytes": 65536, "source": "synthetic fixture"}
    cfg = dict(profile, workspaces=[record])
    matched = run_prediction(graph, SINGLE, hardware_profile=cfg)
    other = run_prediction(graph, SINGLE, hardware_profile=dict(cfg, hardware="910B2"))
    assert matched.steady_peak["peak_bytes"] > original.steady_peak["peak_bytes"]
    assert original.steady_peak == other.steady_peak
    assert any("Unmatched workspace" in s for s in other.unknown_items)


def test_hardware_fingerprint_and_catalog_are_isolated():
    catalog = hardware_capabilities()
    catalog["A3"]["embedding_backward"].clear()
    assert hardware_capabilities("A3")["embedding_backward"]
    r = search_configurations(attention(), SINGLE, hardware_profile=PROFILE, space={})
    with pytest.raises(ValueError, match="same workload"):
        search_configurations(attention(), SINGLE, hardware_profile=dict(PROFILE, hardware="910B2"),
                              space={}, resume_from=r)
    no_capacity = dict(PROFILE, hccl_buffers_mib=[1])
    r = search_configurations(attention(), SINGLE, hardware_profile=no_capacity, space={}, capacity_bytes=8192)
    assert r["capacity_bytes"] == 8192 and r["best"] is not None
    assert any("informational only" in s for s in r["assumptions"])


@pytest.mark.parametrize("bad", [dict(hardware="A3", arch="regbase"), dict(device_capacity_bytes=True),
                                 dict(safety_margin_bytes=-1), dict(hccl_buffers_mib=[0]),
                                 dict(operator_support={"flash_attention": 0}), dict(operator_support={"etc": True})])
def test_invalid_profile(bad):
    with pytest.raises(ValueError):
        replace(SINGLE, backend=bad)


def test_profile_constraints_and_shared_evidence(tmp_path):
    cfg = dict(PROFILE, operator_support={"flash_attention": False, "use_fused_rmsnorm": False})
    model = Path(__file__).resolve().parents[1] / "skills/npu-memory-modeling/examples/qwen25_0.5b_graph.json"
    raw = json.loads(model.read_bytes())
    raw["dims"].update(B=1, S=128)
    report = search_configurations(raw, cards=2, hardware_profile=cfg, space="auto", budget=1)
    assert report["axes"]["flash_attention"] == report["axes"]["use_fused_rmsnorm"] == [False]
    assert report["best"]["plan"]["backend"] == cfg
    assert report["best"]["resolved_config"]["hardware"]["effective_arch"] == "DAV_2201"
    explicit = search_configurations(raw, cards=2, hardware_profile=cfg, space={"flash_attention": [True]})
    assert explicit["prefiltered"] == 1 and explicit["predict_calls"] == 0
    with pytest.raises(ValueError, match="conflicts"):
        search_configurations(raw, cards=2, hardware_profile=cfg, capabilities={"flash_attention": [True]})
    (tmp_path / "env.json").write_text(json.dumps({"hardware": "950DT"}))
    facts = extract_facts(tmp_path, config="env.json")
    with pytest.raises(ValueError, match="conflict"):
        search_configurations(raw, cards=2, hardware_profile=cfg, facts=facts, evidence_root=tmp_path)


def test_probe_and_cli_roundtrip(tmp_path, monkeypatch, capsys):
    assert main(["hardware-capabilities", "--hardware", "A3"]) == 0
    assert json.loads(capsys.readouterr().out)["npu_arch"] == 2201
    props = SimpleNamespace(name="Ascend910_9381", total_memory=64 * 1024**3)
    npu = SimpleNamespace(device_count=lambda: 2, get_device_properties=lambda i: [None, props][i])
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu=npu, __version__="2.10.0.post7"))
    profile = tmp_path / "device.json"
    assert main(["probe-hardware", "--device", "1", "--out", str(profile), "--cann", "9.2.0"]) == 0
    assert json.loads(profile.read_bytes())["device_capacity_bytes"] == props.total_memory
    graph = tmp_path / "model.json"
    attention().to_json(graph)
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(dict(framework_profile=SINGLE.framework_profile, sharding_strategy="none")))
    space = tmp_path / "space.json"
    space.write_text("{}")
    inputs = ["--model-graph", str(graph), "--plan", str(plan), "--hardware-profile", str(profile)]
    assert main(["predict", *inputs, "--out", str(tmp_path / "pred")]) == 0
    assert main(["search", *inputs, "--space", str(space), "--out", str(tmp_path / "r.json")]) == 0
    pred = json.loads((tmp_path / "pred/prediction_summary.json").read_bytes())
    r = json.loads((tmp_path / "r.json").read_bytes())
    assert r["hardware"]["budget"] == pred["framework_profile"]["audit"]["hardware"]["budget"]
    assert r["best"]["steady_bytes"] == pred["steady_peak"]["peak_bytes"]
