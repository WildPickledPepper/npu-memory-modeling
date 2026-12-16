"""Tests for composable RuntimeSpec, bug fixes, and unseen-framework composition without engine edits."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from mempred import (  # noqa: E402
    GIB,
    CustomRuntimeHook,
    ModelGraphBuilder,
    ResidentBufferSpec,
    RuntimeSpec,
    ShardingRule,
    TrainingPlan,
    compute_static_ledger,
    run_prediction,
)
from model_recipes import build_hf_causal_lm_graph  # noqa: E402


def _tinyllama_cfg() -> Path:
    return ROOT / "configs" / "models" / "heldout" / "TinyLlama-1.1B-Chat-v1.0.json"


def _qwen25_05b_cfg() -> Path:
    return ROOT / "configs" / "models" / "qwen2.5_0.5b.json"


def test_partial_tp_rules_match_ffn_only_sharding():
    g = build_hf_causal_lm_graph(_tinyllama_cfg(), seq_len=256, checkpoint=True)
    # Full TP=4 vs FFN-only TP=4
    p_full_tp = TrainingPlan(
        framework_profile="pytorch_2.x_single",
        world_size=4,
        fsdp_size=1,
        tp_size=4,
        sharding_strategy="none",
        master_dtype="none",
        moment_dtype="bf16",
    )
    rs_ffn_only = RuntimeSpec(
        profile_id="custom:ffn_only_tp4",
        tp_default_all_params=False,
        tp_rules=(ShardingRule(pattern="mlp", match_field="role", tp_size=4),),
    )
    p_ffn_tp = TrainingPlan(
        framework_profile="custom:ffn_only_tp4",
        runtime_spec=rs_ffn_only,
        world_size=4,
        fsdp_size=1,
        tp_size=4,
        sharding_strategy="none",
        master_dtype="none",
        moment_dtype="bf16",
    )
    s_full = compute_static_ledger(g.manifest, p_full_tp)
    s_ffn = compute_static_ledger(g.manifest, p_ffn_tp)
    # TinyLlama FFN params = 22 * 3 * 5632 * 2048 = 761,266,176; non-FFN = 338,782,208
    # Under FFN-only TP4: 338,782,208 + 761,266,176 // 4 = 529,098,752 params -> *2 bytes
    expected_y1 = (338_782_208 + 761_266_176 // 4) * 2
    assert s_ffn.y1_weight == expected_y1
    assert s_ffn.y1_weight > s_full.y1_weight


def test_fill_drain_pipeline_across_all_four_stages_conserves_and_differs():
    g = build_hf_causal_lm_graph(_tinyllama_cfg(), seq_len=256, checkpoint=True)
    # Balance 22 layers cleanly across 4 stages (5, 5, 6, 6)
    stage_groups = {
        0: ("embedding", "layer.0", "layer.1", "layer.2", "layer.3", "layer.4"),
        1: ("layer.5", "layer.6", "layer.7", "layer.8", "layer.9"),
        2: ("layer.10", "layer.11", "layer.12", "layer.13", "layer.14", "layer.15"),
        3: ("layer.16", "layer.17", "layer.18", "layer.19", "layer.20", "layer.21", "norm", "lm_head"),
    }
    peaks = []
    for stg in range(4):
        p = TrainingPlan(
            framework_profile="pytorch_2.x_single",
            world_size=4,
            fsdp_size=1,
            pp_size=4,
            pp_stage=stg,
            pp_schedule="fill_drain",
            pp_stage_groups=stage_groups,
            grad_accum_steps=4,
            sharding_strategy="none",
            weight_dtype="bf16",
            compute_dtype="bf16",
            grad_dtype="bf16",
            moment_dtype="bf16",
            master_dtype="none",
            optimizer="adamw_foreach",
        )
        res = run_prediction(g, p)
        assert res.event_table[-1]["after_bytes"] == res.static_ledger.resident_steady_bytes
        peaks.append(res.steady_peak["peak_bytes"])
        if stg > 0:
            assert any("pp.recv_act" in r["op"] and "pp.send_grad" in "".join(x["op"] for x in res.event_table) for r in res.event_table)
    assert peaks[3] > peaks[2]  # stage 3 holds lm_head + loss + 6 layers vs stage 2's 6 layers only


def test_zero_grad_set_to_none_false_single_card_no_pinned_leak():
    g = build_hf_causal_lm_graph(_qwen25_05b_cfg(), seq_len=256, checkpoint=False)
    p = TrainingPlan(
        framework_profile="pytorch_2.x_single",
        world_size=1,
        fsdp_size=1,
        sharding_strategy="none",
        zero_grad_set_to_none=False,
        optimizer="adamw_foreach",
    )
    res = run_prediction(g, p)
    assert res.static_ledger.y4_grad_buffer > 0
    assert res.event_table[-1]["after_bytes"] == res.static_ledger.resident_steady_bytes


def test_noreshard_frees_ag_comm_buffer_and_pure_npu_hsdp_defers_rs_shard():
    g = build_hf_causal_lm_graph(_qwen25_05b_cfg(), seq_len=256, checkpoint=True)

    # 1. noreshard2 frees temporary all_gather comm buffer after forward copy-out
    p_noreshard = TrainingPlan(
        framework_profile="pytorch_2.10_fsdp2",
        world_size=4,
        fsdp_size=4,
        sharding_strategy="fsdp2",
        reshard_after_forward=False,
        optimizer="adamw_foreach",
    )
    r_nr = run_prediction(g, p_noreshard)
    assert any("fsdp.free_ag_comm" in r["op"] for r in r_nr.event_table)
    # Peak gathered weights must not exceed 1x full model compute bytes + tiny padding
    assert r_nr.steady_peak["by_category_bytes"].get("comm_buffer", 0) < 0.5 * GIB

    # 2. Pure-NPU HSDP holds FP32 reduce_scatter shards alongside BF16 grads until final_callback
    p_hsdp = TrainingPlan(
        framework_profile="pytorch_2.10_fsdp2",
        world_size=4,
        fsdp_size=2,
        sharding_strategy="hsdp",
        cpu_offload_params=False,
        cpu_offload_optimizer=False,
        optimizer="adamw_foreach",
    )
    r_hsdp = run_prediction(g, p_hsdp)
    assert r_hsdp.plan_summary["effective_hsdp_defer_sync"] is True
    assert any("hsdp.root_post_backward_final_callback" in r["op"] for r in r_hsdp.event_table)
    assert r_hsdp.steady_peak["by_category_bytes"].get("grad_shard", 0) > 0
    assert r_hsdp.steady_peak["by_category_bytes"].get("gradient", 0) > 0


def test_ddp_vs_accelerate_and_custom_fsdp1_and_zero3_via_runtime_spec():
    g = build_hf_causal_lm_graph(_qwen25_05b_cfg(), seq_len=256, checkpoint=True)

    # 1. Default DDP (gradient_as_bucket_view=True): Y4 persistent, 1x opt temp
    p_ddp = TrainingPlan(
        framework_profile="pytorch_2.x_ddp",
        world_size=4,
        fsdp_size=1,
        sharding_strategy="ddp",
        optimizer="adamw_foreach",
    )
    r_ddp = run_prediction(g, p_ddp)
    assert r_ddp.static_ledger.y4_grad_buffer > 0

    # 2. Accelerate (DDP with gradient_as_bucket_view=False): Y4 persistent + extra param.grad until zero_grad
    p_acc = TrainingPlan(
        framework_profile="custom:accelerate_ddp",
        runtime_spec=RuntimeSpec(
            profile_id="custom:accelerate_ddp",
            framework="Accelerate",
            version="1.16.0",
            persistent_grad_buffer=True,
            separate_param_grad_copy=True,
        ),
        world_size=4,
        fsdp_size=1,
        sharding_strategy="ddp",
        optimizer="adamw_foreach",
    )
    r_acc = run_prediction(g, p_acc, allow_assumptions=True)
    assert r_acc.static_ledger.y4_grad_buffer == r_ddp.static_ledger.y4_grad_buffer
    assert r_acc.steady_peak["peak_bytes"] > r_ddp.steady_peak["peak_bytes"]
    assert r_acc.event_table[-1]["after_bytes"] == r_acc.static_ledger.resident_steady_bytes

    # 3. ZeRO-3 with declared reduce_bucket + flat single-tensor optimizer scratch
    p_z3 = TrainingPlan(
        framework_profile="deepspeed_zero3",
        runtime_spec=RuntimeSpec(resident_buffers=(ResidentBufferSpec("ds.reduce_bucket", 64_000_000),)),
        world_size=4,
        fsdp_size=4,
        sharding_strategy="zero3",
        master_dtype="fp32",
        moment_dtype="fp32",
        optimizer="adamw_foreach",
    )
    r_z3 = run_prediction(g, p_z3)
    assert r_z3.static_ledger.y6_other_buffer == 64_000_000
    assert r_z3.static_ledger.y4_grad_buffer > 0
    assert any("single_tensor_adam_flat" in r["op"] for r in r_z3.event_table)

    # 4. ZeRO-1 & ZeRO-2 must size flat FP32 grad + 2x adam temps by opt-sharded elements (not unsharded trainable weights)
    for prof, strat in (("deepspeed_zero1", "zero1"), ("deepspeed_zero2", "zero2")):
        p_z = TrainingPlan(
            framework_profile=prof,
            world_size=4,
            fsdp_size=4,
            sharding_strategy=strat,
            master_dtype="fp32",
            moment_dtype="fp32",
            optimizer="adamw_foreach",
        )
        r_z = run_prediction(g, p_z)
        opt_sharded_elems = r_z.static_ledger.y3_optimizer // (4 * 2)
        total_trainable = sum(
            gdata.get("trainable_shard_elements", gdata["shard_elements"])
            for gdata in r_z.static_ledger.group_bytes.values()
        )
        assert 0 < opt_sharded_elems < total_trainable
        adam_ev = next(
            ev for ev in r_z.event_table if ev["step"] == 2 and "single_tensor_adam_flat" in ev["op"]
        )
        assert adam_ev["by_category_bytes"].get("optimizer_temp", 0) == 3 * opt_sharded_elems * 4
        assert r_z.event_table[-1]["after_bytes"] == r_z.static_ledger.resident_steady_bytes


def test_custom_runtime_hook_and_embedding_backward_workspace():
    b = ModelGraphBuilder("emb_test")
    b.add_param("emb.weight", "emb", (1000, 128), dtype="bf16", role="embed")
    x = b.add_input("ids", (1, 16), dtype="int64", requires_grad=False)
    with b.block("emb", wrap_unit="emb", inputs=(x,)):
        h = b.embedding(x, "emb.weight", id="emb.fwd")
        b._cur_block.ops[-1].attrs["backward_accum_dtype"] = "fp32"
    with b.block("loss", is_loss_block=True, inputs=(h,)):
        b.square_mean_loss(h, id="loss")
    g_ws = b.build()

    rs_hook = RuntimeSpec(
        profile_id="custom:hook_demo",
        custom_hooks=(
            CustomRuntimeHook(
                name="custom_step_scratch",
                phase="optimizer_step",
                nbytes="total_param_bytes * 2",
                category="workspace",
                release_at="optimizer_step",
            ),
        ),
    )
    p = TrainingPlan(
        framework_profile="custom:hook_demo",
        runtime_spec=rs_hook,
        world_size=1,
        fsdp_size=1,
        sharding_strategy="none",
    )
    res = run_prediction(g_ws, p, allow_assumptions=True)
    bwd_ev = next(r for r in res.event_table if r["step"] == 2 and r["op"] == "emb.fwd.backward")
    # Default dw (bf16 = 1000*128*2 = 256000) + backward_accum_dtype="fp32" workspace (512000)
    assert bwd_ev["by_category_bytes"].get("workspace", 0) == 1000 * 128 * 4
    assert any("hook.custom_step_scratch" in r["op"] for r in res.event_table)
    assert res.event_table[-1]["after_bytes"] == res.static_ledger.resident_steady_bytes


def test_mixtral_moe_intermediate_fallback_without_checkpoint(tmp_path: Path):
    cfg = {
        "model_type": "mixtral",
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_local_experts": 8,
        "num_experts_per_tok": 2,
        "vocab_size": 512,
        "torch_dtype": "bfloat16",
    }
    cfg_path = tmp_path / "mixtral.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    g = build_hf_causal_lm_graph(cfg_path, seq_len=64, batch_size=1, checkpoint=False)
    p = TrainingPlan(
        framework_profile="pytorch_2.10_fsdp2",
        world_size=4,
        fsdp_size=4,
        ep_size=4,
        sharding_strategy="fsdp2",
    )
    res = run_prediction(g, p)
    assert res.static_ledger.y1_weight > 0
    assert res.steady_peak["peak_bytes"] > res.static_ledger.resident_steady_bytes
    assert res.event_table[-1]["after_bytes"] == res.static_ledger.resident_steady_bytes


def test_fsdp2_grad_accum_flushes_async_reduce_each_microbatch():
    g = build_hf_causal_lm_graph(_qwen25_05b_cfg(), seq_len=256, checkpoint=True)
    results = {}
    for ga in (1, 2, 4):
        p = TrainingPlan(
            framework_profile="pytorch_2.10_fsdp2",
            world_size=4,
            fsdp_size=4,
            sharding_strategy="fsdp2",
            grad_accum_steps=ga,
            grad_sync_mode="every_microbatch",
            weight_dtype="bf16",
            compute_dtype="bf16",
            reduce_dtype="fp32",
            grad_dtype="bf16",
            master_dtype="none",
            moment_dtype="bf16",
            optimizer="adamw_foreach",
        )
        res = run_prediction(g, p)
        assert res.event_table[-1]["after_bytes"] == res.static_ledger.resident_steady_bytes
        results[ga] = res

    # Microbatch >= 2 carries 1x sharded BF16 .grad across microbatches, NOT leaked pending_rs comm buffer
    fwd_diff = results[2].phase_peaks["step2:forward"]["peak_bytes"] - results[1].phase_peaks["step2:forward"]["peak_bytes"]
    assert fwd_diff == results[1].static_ledger.y1_weight
    assert results[2].steady_peak["peak_bytes"] == results[4].steady_peak["peak_bytes"]

    with pytest.raises(ValueError, match="grad_sync_mode"):
        TrainingPlan(grad_sync_mode="invalid_mode")
