"""Tests for MemoryGraph invariants, versioned framework runtimes, and snapshot/seal integrity."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from mempred import (  # noqa: E402
    GIB,
    ModelGraphSpec,
    TrainingPlan,
    replay_snapshot,
    run_prediction,
    write_prediction_bundle,
)
from model_recipes import build_hf_causal_lm_graph  # noqa: E402


def test_conservation_lower_bound_and_framework_profile():
    graph = build_hf_causal_lm_graph(
        ROOT / "configs" / "models" / "qwen2.5_0.5b.json",
        seq_len=512,
        checkpoint=True,
        attention_impl="flash",
        loss_impl="raw_ce",
    )
    plan = TrainingPlan(
        framework_profile="pytorch_2.10_fsdp2",
        world_size=4,
        fsdp_size=4,
        optimizer="adamw_foreach",
        master_dtype="none",
        moment_dtype="bf16",
    )
    res = run_prediction(graph, plan)

    eids = [r["event_id"] for r in res.event_table]
    assert eids == list(range(len(res.event_table)))
    assert res.event_table[-1]["after_bytes"] == res.static_ledger.resident_steady_bytes
    assert res.static_ledger.resident_init_bytes < res.static_ledger.resident_steady_bytes
    assert res.steady_peak["reconciled_live_bytes"] == res.steady_peak["peak_bytes"]
    assert res.cold_peak["reconciled_live_bytes"] == res.cold_peak["peak_bytes"]

    assert res.framework_profile["profile_id"] == "pytorch_2.10_fsdp2"
    assert res.reserved_lower_bound["lower_bound_bytes"] == res.steady_peak["peak_bytes"]
    assert res.reserved_lower_bound["allocator_fragmentation"] == "unknown"


def test_hsdp_act_offload_ep_1f1b_and_fine_grained_moe():
    # DeepSeek V3 4L MoE (layer 0 dense, layers 1..3 MoE)
    ds_cfg = ROOT / "configs" / "models" / "deepseek_v3_4l_demo.json"

    # 1. HSDP 2x2 deferred DP sync keeps grad shards until final_callback
    g_hsdp = build_hf_causal_lm_graph(ds_cfg, seq_len=512, checkpoint=True, attention_impl="flash", loss_impl="raw_ce")
    p_hsdp = TrainingPlan(
        framework_profile="pytorch_2.10_fsdp2",
        world_size=4,
        fsdp_size=2,
        sharding_strategy="hsdp",
        cpu_offload_params=True,
        cpu_offload_optimizer=True,
        optimizer="adamw_fused",
    )
    r_hsdp = run_prediction(g_hsdp, p_hsdp)
    assert any("hsdp.root_post_backward_final_callback" in r["op"] for r in r_hsdp.event_table)
    assert r_hsdp.steady_peak["by_category_bytes"].get("grad_shard", 0) > 0.5 * GIB

    # 2. Activation offload caps live checkpoints to 2-layer prefetch window
    p_act = TrainingPlan(
        framework_profile="pytorch_2.10_fsdp2",
        world_size=4,
        fsdp_size=4,
        cpu_offload_params=True,
        cpu_offload_optimizer=True,
        activation_offload=True,
        activation_offload_prefetch_window=2,
    )
    r_act = run_prediction(g_hsdp, p_act)
    # 1 * 512 * 2048 * 2 = 2 MiB per boundary -> <= 2 boundaries (4 MiB)
    assert r_act.steady_peak["by_category_bytes"].get("checkpoint", 0) <= 4 * 1024 * 1024

    # 3. EP=4 All-to-All + fine-grained MoE wrap (.experts / .non_expert)
    g_ep = build_hf_causal_lm_graph(ds_cfg, seq_len=256, checkpoint=True, attention_impl="flash", loss_impl="chunked_cce", fine_grained_moe=True)
    p_ep = TrainingPlan(
        framework_profile="pytorch_2.10_fsdp2",
        world_size=4,
        fsdp_size=4,
        ep_size=4,
        fwd_prefetch=1,
        bwd_prefetch=1,
        optimizer="adamw_fused",
    )
    r_ep = run_prediction(g_ep, p_ep)
    assert r_ep.event_table[-1]["after_bytes"] == r_ep.static_ledger.resident_steady_bytes
    assert any("ep.dispatch" in r["op"] or "ep.combine" in r["op"] for r in r_ep.event_table)
    assert any("layer.1.experts" in r["op"] for r in r_ep.event_table)
    assert any("layer.1.non_expert" in r["op"] for r in r_ep.event_table)

    # 4. 1F1B pipeline schedule across 2 stages
    g_pp = build_hf_causal_lm_graph(ROOT / "configs" / "models" / "qwen3_8b.json", seq_len=256, checkpoint=True, attention_impl="flash")
    p_pp = TrainingPlan(
        framework_profile="pytorch_2.x_single",
        world_size=2,
        pp_size=2,
        pp_stage=0,
        pp_schedule="1f1b",
        fsdp_size=1,
        sharding_strategy="none",
        grad_accum_steps=4,
    )
    r_pp = run_prediction(g_pp, p_pp)
    assert any("pp.send_act" in r["op"] for r in r_pp.event_table)
    assert r_pp.event_table[-1]["after_bytes"] == r_pp.static_ledger.resident_steady_bytes


def test_eager_softmax_backward_and_release_logits_toggle():
    smol_cfg = ROOT / "configs" / "models" / "heldout" / "SmolLM2-360M.json"
    g_rel = build_hf_causal_lm_graph(smol_cfg, seq_len=2048, checkpoint=True, attention_impl="eager", loss_impl="raw_ce", release_logits_before_backward=True)
    g_keep = build_hf_causal_lm_graph(smol_cfg, seq_len=2048, checkpoint=True, attention_impl="eager", loss_impl="raw_ce", release_logits_before_backward=False)
    p = TrainingPlan(framework_profile="pytorch_2.x_single", world_size=1, fsdp_size=1, sharding_strategy="none", optimizer="adamw_foreach")

    r_rel = run_prediction(g_rel, p)
    r_keep = run_prediction(g_keep, p)
    assert "softmax.backward" in r_rel.steady_peak["op"]
    assert r_keep.phase_peaks["step2:backward"]["peak_bytes"] > r_rel.phase_peaks["step2:backward"]["peak_bytes"]


def test_experts_eager_vs_grouped_matmul_scratch():
    ds_cfg = ROOT / "configs" / "models" / "deepseek_v3_4l_demo.json"
    g_eager = build_hf_causal_lm_graph(ds_cfg, seq_len=256, checkpoint=True, experts_impl="eager", loss_impl="chunked_cce")
    g_gmm = build_hf_causal_lm_graph(ds_cfg, seq_len=256, checkpoint=True, experts_impl="grouped_matmul", loss_impl="chunked_cce")
    p = TrainingPlan(framework_profile="pytorch_2.x_single", world_size=1, fsdp_size=1, sharding_strategy="none")

    r_eager = run_prediction(g_eager, p)
    r_gmm = run_prediction(g_gmm, p)
    ev_eager = next(r for r in r_eager.event_table if r["step"] == 2 and r["op"] == "layer.3.moe.gate_up.backward")
    ev_gmm = next(r for r in r_gmm.event_table if r["step"] == 2 and r["op"] == "layer.3.moe.gate_up.backward")
    assert ev_eager["by_category_bytes"].get("workspace", 0) == 0
    assert ev_gmm["by_category_bytes"].get("workspace", 0) == 16 * 2048 * 2048 * 2
    assert ev_gmm["peak_bytes"] - ev_eager["peak_bytes"] == 16 * 2048 * 2048 * 2


def test_snapshot_replay_safety_and_seal_bundle(tmp_path: Path):
    snap_ok = tmp_path / "ok.pickle"
    payload = {
        "device_traces": [
            [
                {"action": "workspace_snapshot", "addr": 100, "size": 500},
                {"action": "alloc", "addr": 100, "size": 500},
                {"action": "alloc", "addr": 200, "size": 1024, "frames": [{"filename": "model.py", "name": "fwd", "line": 10}]},
                {"action": "alloc", "addr": 300, "size": 2048, "frames": [{"filename": "model.py", "name": "bwd", "line": 42}]},
                {"action": "free_requested", "addr": 300, "size": 2048},
                {"action": "free_requested", "addr": 200, "size": 1024},
            ]
        ],
        "segments": [
            {"device": 0, "blocks": [{"size": 512, "state": "active_allocated"}]}
        ],
    }
    snap_ok.write_bytes(pickle.dumps(payload))
    info = replay_snapshot(snap_ok)
    assert info["excluded_workspace_bytes"] == 500
    assert info["start_allocated_bytes"] == 512
    assert info["peak_allocated_bytes"] == 512 + 1024 + 2048
    assert info["trigger_stack"] == "model.py:bwd:42"

    class Evil:
        def __reduce__(self):
            return (os.system, ("echo pwned",))

    snap_bad = tmp_path / "evil.pickle"
    snap_bad.write_bytes(pickle.dumps(Evil()))
    with pytest.raises(pickle.UnpicklingError):
        replay_snapshot(snap_bad)

    g = ModelGraphSpec.from_json(ROOT / "skills" / "npu-memory-modeling" / "examples" / "qwen25_0.5b_graph.json")
    p = TrainingPlan(framework_profile="pytorch_2.x_single", world_size=1, fsdp_size=1, sharding_strategy="none")
    res = run_prediction(g, p)
    out_dir = tmp_path / "sealed-bundle"
    paths = write_prediction_bundle(res, out_dir)
    seal = json.loads(Path(paths["seal_json"]).read_text(encoding="utf-8"))
    assert seal["schema_version"] == "mempred-seal-v2"
    assert "frameworks/pytorch_fsdp2.py" in seal["engine_source_sha256"]
    recorded_hash = seal.pop("bundle_sha256")
    recomputed = hashlib.sha256(
        json.dumps(seal, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert recorded_hash == recomputed
    for fname, digest in seal["artifacts_sha256"].items():
        assert hashlib.sha256((out_dir / fname).read_bytes()).hexdigest() == digest
