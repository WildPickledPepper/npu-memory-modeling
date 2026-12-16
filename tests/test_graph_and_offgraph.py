"""Tests for MemoryGraph invariants and off-graph runtime mechanisms."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mempred import (  # noqa: E402
    GIB,
    TrainingPlan,
    load_model_spec,
    replay_snapshot,
    run_prediction,
    write_prediction_bundle,
)


def test_conservation_reconciliation_and_event_ordering():
    model = load_model_spec(ROOT / "configs" / "models" / "qwen2.5_0.5b.json")
    plan = TrainingPlan(
        world_size=4,
        fsdp_size=4,
        micro_batch_size=1,
        sequence_length=512,
        optimizer="adamw_foreach",
        master_dtype="none",
        moment_dtype="bf16",
    )
    res = run_prediction(model, plan)

    # Event IDs strictly contiguous & monotonically sorted
    eids = [r["event_id"] for r in res.event_table]
    assert eids == list(range(len(res.event_table)))

    # Conservation: final after_bytes == static resident steady bytes
    assert res.event_table[-1]["after_bytes"] == res.static_ledger.resident_steady_bytes
    assert res.static_ledger.resident_init_bytes < res.static_ledger.resident_steady_bytes

    # Exact peak live-block reconciliation
    assert res.steady_peak["reconciled_live_bytes"] == res.steady_peak["peak_bytes"]
    assert res.cold_peak["reconciled_live_bytes"] == res.cold_peak["peak_bytes"]


def test_hsdp_deferred_sync_and_act_offload_and_ep_and_1f1b():
    q4 = load_model_spec(ROOT / "configs" / "models" / "qwen4_moe_64e.json")

    # HSDP retains grad shards until hsdp.root_post_backward_final_callback
    s3_plan = TrainingPlan.from_json(ROOT / "configs" / "plans" / "qwen4_s3_hsdp2x2_offload.json")
    s3_res = run_prediction(q4, s3_plan)
    assert any("hsdp.root_post_backward_final_callback" in r["op"] for r in s3_res.event_table)
    assert s3_res.steady_peak["by_category_bytes"].get("grad_shard", 0) > 15 * GIB

    # Activation offload caps checkpoint memory to 2-layer window (2 * 64 MiB = 0.125 GiB)
    s5_plan = TrainingPlan.from_json(ROOT / "configs" / "plans" / "qwen4_s5_seq4k_chunkloss_actoffload.json")
    s5_res = run_prediction(q4, s5_plan)
    assert s5_res.steady_peak["by_category_bytes"].get("checkpoint", 0) <= 0.16 * GIB

    # EP=4 emits All-to-All communication events
    s4_plan = TrainingPlan.from_json(ROOT / "configs" / "plans" / "qwen4_s4_ep4_all2all_offload.json")
    s4_res = run_prediction(q4, s4_plan)
    assert any("ep.dispatch" in r["op"] or "ep.combine" in r["op"] for r in s4_res.event_table)

    # 1F1B pipeline schedule across 2 stages
    q3 = load_model_spec(ROOT / "configs" / "models" / "qwen3_8b.json")
    pp_plan = TrainingPlan(
        world_size=2,
        pp_size=2,
        pp_stage=0,
        pp_schedule="1f1b",
        fsdp_size=1,
        sharding_strategy="none",
        grad_accum_steps=4,
        micro_batch_size=1,
        sequence_length=256,
        activation_checkpointing="full_layer",
    )
    pp_res = run_prediction(q3, pp_plan)
    assert any("pp.send_act" in r["op"] for r in pp_res.event_table)
    assert pp_res.event_table[-1]["after_bytes"] == pp_res.static_ledger.resident_steady_bytes


def test_fine_grained_moe_wrap_and_eager_softmax_backward_and_release_logits():
    q4 = load_model_spec(ROOT / "configs" / "models" / "qwen4_moe_64e.json")
    s2_plan = TrainingPlan.from_json(ROOT / "configs" / "plans" / "qwen4_s2_fine_prefetch.json")
    s2_res = run_prediction(q4, s2_plan)
    assert s2_res.event_table[-1]["after_bytes"] == s2_res.static_ledger.resident_steady_bytes
    assert any("layer.0.experts" in r["op"] or "layer.0.experts" in r["module"] for r in s2_res.event_table)
    assert any("layer.0.non_expert" in r["op"] or "layer.0.non_expert" in r["module"] for r in s2_res.event_table)

    smol = load_model_spec(ROOT / "configs" / "models" / "heldout" / "SmolLM2-360M.json")
    p_rel = TrainingPlan(
        world_size=1,
        fsdp_size=1,
        sharding_strategy="none",
        micro_batch_size=1,
        sequence_length=2048,
        activation_checkpointing="full_layer",
        attention_impl="eager",
        loss_impl="raw_ce",
        optimizer="adamw_foreach",
        release_logits_before_backward=True,
    )
    p_keep = TrainingPlan(
        world_size=1,
        fsdp_size=1,
        sharding_strategy="none",
        micro_batch_size=1,
        sequence_length=2048,
        activation_checkpointing="full_layer",
        attention_impl="eager",
        loss_impl="raw_ce",
        optimizer="adamw_foreach",
        release_logits_before_backward=False,
    )
    r_rel = run_prediction(smol, p_rel)
    r_keep = run_prediction(smol, p_keep)
    assert "softmax.backward" in r_rel.steady_peak["op"]
    assert r_keep.phase_peaks["step2:backward"]["peak_bytes"] > r_rel.phase_peaks["step2:backward"]["peak_bytes"]


def test_snapshot_replay_safety_and_seal_bundle(tmp_path: Path):
    import hashlib
    import json
    import os
    import pickle
    import pytest

    # 1. Safe replay including Ascend workspace_snapshot handling
    snap_ok = tmp_path / "ok.pickle"
    payload = {
        "device_traces": [
            [
                {"action": "workspace_snapshot", "addr": 100, "size": 500},
                {"action": "alloc", "addr": 100, "size": 500},  # frameless workspace alloc -> omitted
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

    # 2. Malicious arbitrary class/callable payload must be rejected before instantiation
    class Evil:
        def __reduce__(self):
            return (os.system, ("echo pwned",))

    snap_bad = tmp_path / "evil.pickle"
    snap_bad.write_bytes(pickle.dumps(Evil()))
    with pytest.raises(pickle.UnpicklingError):
        replay_snapshot(snap_bad)

    # 3. Verify seal.json bundle integrity
    q2 = load_model_spec(ROOT / "configs" / "models" / "qwen2.5_0.5b.json")
    res = run_prediction(q2, TrainingPlan(world_size=1, fsdp_size=1, sharding_strategy="none", sequence_length=128))
    out_dir = tmp_path / "sealed-bundle"
    paths = write_prediction_bundle(res, out_dir)
    seal_path = Path(paths["seal_json"])
    assert seal_path.is_file()
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    assert seal["schema_version"] == "mempred-seal-v1"
    recorded_hash = seal.pop("bundle_sha256")
    recomputed = hashlib.sha256(
        json.dumps(seal, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert recorded_hash == recomputed
    for fname, digest in seal["artifacts_sha256"].items():
        assert hashlib.sha256((out_dir / fname).read_bytes()).hexdigest() == digest
