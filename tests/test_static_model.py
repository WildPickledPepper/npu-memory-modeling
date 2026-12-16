"""Tests for model-agnostic 7-item static resident memory accounting and zero-empirical invariants."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mempred import (  # noqa: E402
    BufferSpec,
    ModelManifest,
    ParameterSpec,
    TrainingPlan,
    compute_interaction,
    compute_static_ledger,
)
from mempred.static_model import chunk_dim0_numel  # noqa: E402


def _two_part_fp32_manifest() -> ModelManifest:
    return ModelManifest(
        name="toy_interaction",
        parameters=(
            ParameterSpec("body.weight", "body", (900, 1000), "fp32", "mlp"),
            ParameterSpec("lm_head.weight", "lm_head", (100, 1000), "fp32", "head"),
        ),
    )


def test_zero_empirical_constants_in_plan_and_configs():
    assert not hasattr(TrainingPlan, "reserved_overhead_low")
    assert not hasattr(TrainingPlan, "reserved_overhead_high")
    for pfile in sorted((ROOT / "configs" / "plans").glob("*.json")):
        raw = json.loads(pfile.read_text(encoding="utf-8"))
        assert raw.get("base_runtime_bytes", 0) == 0, f"Unexpected measured residual in {pfile}"
        plan = TrainingPlan.from_json(pfile)
        assert plan.base_runtime_bytes == 0


def test_tied_weights_deduplication():
    manifest = ModelManifest.from_json(ROOT / "skills" / "npu-memory-modeling" / "examples" / "qwen25_0.5b_graph.json")
    plan = TrainingPlan(
        framework_profile="pytorch_2.x_single",
        world_size=1,
        fsdp_size=1,
        sharding_strategy="none",
        weight_dtype="bf16",
        moment_dtype="fp32",
        master_dtype="none",
        optimizer="adamw_fused",
    )
    ledger = compute_static_ledger(manifest, plan)
    embed_entry = next(e for e in ledger.entries if e.name == "model.embed_tokens.weight")
    assert "lm_head.weight" in embed_entry.aliases
    assert not any(e.name == "lm_head.weight" for e in ledger.entries)


def test_uneven_chunk_sharding_and_padding():
    results = [chunk_dim0_numel((10, 4), 3, j) for j in range(3)]
    assert results == [(16, 16), (16, 16), (8, 16)]

    m = ModelManifest(
        name="uneven_chunk",
        parameters=(ParameterSpec("p", "g", (10, 4), "fp32", "embed"),),
    )
    ledgers = [
        compute_static_ledger(
            m,
            TrainingPlan(
                world_size=3,
                fsdp_size=3,
                rank=r,
                sharding_strategy="fsdp2",
                weight_dtype="fp32",
                moment_dtype="fp32",
                optimizer="adamw_fused",
            ),
        )
        for r in range(3)
    ]
    assert [l.y1_weight for l in ledgers] == [64, 64, 32]
    assert [l.y7_padding_meta for l in ledgers] == [0, 0, 32]
    assert ledgers[0].resident_steady_bytes == 192
    assert ledgers[1].resident_steady_bytes == 192


def test_quantization_exact_formula():
    m = ModelManifest(
        name="quant_toy",
        parameters=(ParameterSpec("q", "g", (32, 32), "bf16", "mlp", trainable=False),),
    )
    ledger = compute_static_ledger(
        m,
        TrainingPlan(
            framework_profile="pytorch_2.x_single",
            world_size=1,
            fsdp_size=1,
            sharding_strategy="none",
            weight_dtype="bf16",
            quant_bits=4,
            quant_group_size=64,
            quant_scale_dtype="bf16",
            inference_only=True,
        ),
    )
    assert ledger.y1_weight == 512
    assert ledger.y7_padding_meta == 32
    assert ledger.resident_steady_bytes == 544


def test_interaction_term_exact_example():
    manifest = _two_part_fp32_manifest()
    base = dict(
        world_size=4,
        fsdp_size=4,
        weight_dtype="fp32",
        compute_dtype="fp32",
        reduce_dtype="fp32",
        grad_dtype="fp32",
        moment_dtype="fp32",
        optimizer="adamw_fused",
        zero_grad_set_to_none=True,
    )
    p00 = TrainingPlan(**base, sharding_strategy="none", trainable_scope="full")
    p10 = TrainingPlan(**base, sharding_strategy="none", trainable_scope="head_only")
    p01 = TrainingPlan(**base, sharding_strategy="zero1", trainable_scope="full")
    p11 = TrainingPlan(**base, sharding_strategy="zero1", trainable_scope="head_only")
    assert compute_static_ledger(manifest, p00).resident_steady_bytes == 12_000_000
    assert compute_static_ledger(manifest, p10).resident_steady_bytes == 4_800_000
    assert compute_static_ledger(manifest, p01).resident_steady_bytes == 6_000_000
    assert compute_static_ledger(manifest, p11).resident_steady_bytes == 4_200_000
    assert compute_interaction(manifest, p00, p10, p01, p11) == 5_400_000


def test_adafactor_lora_patterns_zero_grad_and_offload():
    manifest = ModelManifest.from_json(ROOT / "skills" / "npu-memory-modeling" / "examples" / "qwen25_0.5b_graph.json")

    p_keep = TrainingPlan(world_size=1, fsdp_size=1, sharding_strategy="none", zero_grad_set_to_none=False)
    p_drop = TrainingPlan(world_size=1, fsdp_size=1, sharding_strategy="none", zero_grad_set_to_none=True)
    l_keep = compute_static_ledger(manifest, p_keep)
    l_drop = compute_static_ledger(manifest, p_drop)
    assert l_keep.y4_grad_buffer > 0
    assert l_drop.y4_grad_buffer == 0
    assert l_keep.resident_steady_bytes - l_drop.resident_steady_bytes == l_keep.y4_grad_buffer

    l_ada = compute_static_ledger(
        manifest, TrainingPlan(world_size=1, fsdp_size=1, sharding_strategy="none", optimizer="adafactor", moment_dtype="fp32")
    )
    l_adam = compute_static_ledger(
        manifest, TrainingPlan(world_size=1, fsdp_size=1, sharding_strategy="none", optimizer="adamw_fused", moment_dtype="fp32")
    )
    assert 0 < l_ada.y3_optimizer < l_adam.y3_optimizer * 0.1

    l_lora_all = compute_static_ledger(
        manifest, TrainingPlan(world_size=1, fsdp_size=1, sharding_strategy="none", trainable_scope="lora", lora_rank=8)
    )
    l_lora_q = compute_static_ledger(
        manifest,
        TrainingPlan(world_size=1, fsdp_size=1, sharding_strategy="none", trainable_scope="lora", lora_rank=8, lora_target_patterns=("q_proj",)),
    )
    assert 0 < l_lora_q.y3_optimizer < l_lora_all.y3_optimizer < l_adam.y3_optimizer * 0.05

    l_off = compute_static_ledger(
        manifest, TrainingPlan(world_size=4, fsdp_size=4, cpu_offload_params=True, cpu_offload_optimizer=True)
    )
    assert l_off.y1_weight == 0 and l_off.y2_master == 0 and l_off.y3_optimizer == 0
    assert l_off.cpu_resident_bytes > 0
