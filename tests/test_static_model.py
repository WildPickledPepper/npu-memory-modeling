"""Tests for 7-item static resident memory accounting (Y1..Y7)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mempred import (  # noqa: E402
    GIB,
    BufferSpec,
    LayerSpec,
    ModelSpec,
    ParameterSpec,
    TrainingPlan,
    compute_interaction,
    compute_static_ledger,
    load_model_spec,
)
from mempred.static_model import chunk_dim0_numel  # noqa: E402


def _two_part_fp32_model() -> ModelSpec:
    """Toy model matching docs/显存建模.md §2.6 interaction example (P=1,000,000, head=100,000)."""
    params = (
        ParameterSpec("body.weight", "body", (900, 1000), "fp32", "mlp"),
        ParameterSpec("lm_head.weight", "lm_head", (100, 1000), "fp32", "head"),
    )
    return ModelSpec(
        name="toy_interaction",
        model_type="toy",
        architecture_family="transformer",
        hidden_size=1000,
        vocab_size=100,
        num_layers=1,
        tie_word_embeddings=False,
        layers=(),
        parameters=params,
        buffers=(),
    )


def test_tied_weights_deduplication():
    model = load_model_spec(ROOT / "configs" / "models" / "qwen2.5_0.5b.json")
    plan = TrainingPlan(
        world_size=1,
        fsdp_size=1,
        sharding_strategy="none",
        weight_dtype="bf16",
        moment_dtype="fp32",
        master_dtype="none",
        optimizer="adamw_fused",
    )
    ledger = compute_static_ledger(model, plan)
    embed_entry = next(e for e in ledger.entries if e.name == "model.embed_tokens.weight")
    assert "lm_head.weight" in embed_entry.aliases
    assert not any(e.name == "lm_head.weight" for e in ledger.entries)


def test_uneven_chunk_sharding_and_padding():
    # (10, 4) split across 3 ranks -> logical elements [16, 16, 8], padded 16 each
    results = [chunk_dim0_numel((10, 4), 3, j) for j in range(3)]
    assert results == [(16, 16), (16, 16), (8, 16)]

    m = ModelSpec(
        name="uneven_chunk",
        model_type="toy",
        architecture_family="transformer",
        hidden_size=4,
        vocab_size=10,
        num_layers=0,
        tie_word_embeddings=True,
        layers=(),
        parameters=(ParameterSpec("p", "g", (10, 4), "fp32", "embed"),),
        buffers=(),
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
    # Y1 logical weights = 64, 64, 32 B; Y7 padding = 0, 0, 32 B
    assert [l.y1_weight for l in ledgers] == [64, 64, 32]
    assert [l.y7_padding_meta for l in ledgers] == [0, 0, 32]
    # Rank 0 & 1 hold 16*4 + 16*8 = 192 B; Rank 2 logical without padding = 8*4 + 8*8 = 96 B
    assert ledgers[0].resident_steady_bytes == 192
    assert ledgers[1].resident_steady_bytes == 192


def test_quantization_exact_formula():
    # docs/显存建模.md §2.6: n=1024, z=4, g=64, b_scale=2 -> 512 + 32 = 544 B
    m = ModelSpec(
        name="quant_toy",
        model_type="toy",
        architecture_family="transformer",
        hidden_size=32,
        vocab_size=32,
        num_layers=0,
        tie_word_embeddings=True,
        layers=(),
        parameters=(ParameterSpec("q", "g", (32, 32), "bf16", "mlp", trainable=False),),
        buffers=(),
    )
    ledger = compute_static_ledger(
        m,
        TrainingPlan(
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
    # docs/显存建模.md §2.6: F00=12M, F10=4.8M, F01=6M, F11=4.2M -> J=5,400,000 B
    model = _two_part_fp32_model()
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
    assert compute_static_ledger(model, p00).resident_steady_bytes == 12_000_000
    assert compute_static_ledger(model, p10).resident_steady_bytes == 4_800_000
    assert compute_static_ledger(model, p01).resident_steady_bytes == 6_000_000
    assert compute_static_ledger(model, p11).resident_steady_bytes == 4_200_000
    assert compute_interaction(model, p00, p10, p01, p11) == 5_400_000


def test_adafactor_and_lora_and_zero_grad_and_offload():
    model = load_model_spec(ROOT / "configs" / "models" / "qwen2.5_0.5b.json")

    # zero_grad_set_to_none=False creates persistent Y4 gradient buffer
    p_keep = TrainingPlan(world_size=1, fsdp_size=1, sharding_strategy="none", zero_grad_set_to_none=False)
    p_drop = TrainingPlan(world_size=1, fsdp_size=1, sharding_strategy="none", zero_grad_set_to_none=True)
    l_keep = compute_static_ledger(model, p_keep)
    l_drop = compute_static_ledger(model, p_drop)
    assert l_keep.y4_grad_buffer > 0
    assert l_drop.y4_grad_buffer == 0
    assert l_keep.resident_steady_bytes - l_drop.resident_steady_bytes == l_keep.y4_grad_buffer

    # Adafactor produces smaller Y3 than AdamW
    l_ada = compute_static_ledger(
        model, TrainingPlan(world_size=1, fsdp_size=1, sharding_strategy="none", optimizer="adafactor", moment_dtype="fp32")
    )
    l_adam = compute_static_ledger(
        model, TrainingPlan(world_size=1, fsdp_size=1, sharding_strategy="none", optimizer="adamw_fused", moment_dtype="fp32")
    )
    assert 0 < l_ada.y3_optimizer < l_adam.y3_optimizer * 0.1

    # LoRA freezes base weights & shrinks optimizer states dramatically
    l_lora = compute_static_ledger(
        model, TrainingPlan(world_size=1, fsdp_size=1, sharding_strategy="none", trainable_scope="lora", lora_rank=8)
    )
    assert 0 < l_lora.y3_optimizer < l_adam.y3_optimizer * 0.05

    # CPU offload moves weights and optimizer states to cpu_resident_bytes
    l_off = compute_static_ledger(
        model, TrainingPlan(world_size=4, fsdp_size=4, cpu_offload_params=True, cpu_offload_optimizer=True)
    )
    assert l_off.y1_weight == 0 and l_off.y2_master == 0 and l_off.y3_optimizer == 0
    assert l_off.cpu_resident_bytes > 0


def test_s7b_6b_per_param_vs_12b_fp32_master():
    q4 = load_model_spec(ROOT / "configs" / "models" / "qwen4_moe_64e.json")
    p_bf16 = TrainingPlan.from_json(ROOT / "configs" / "plans" / "qwen4_s7b_npu_full_bf16_cce.json")
    p_fp32 = TrainingPlan(
        world_size=4,
        fsdp_size=4,
        cpu_offload_params=False,
        cpu_offload_optimizer=False,
        weight_dtype="bf16",
        master_dtype="fp32",
        moment_dtype="fp32",
        optimizer="adamw_fused",
        base_runtime_bytes=16106127,
    )
    l_bf16 = compute_static_ledger(q4, p_bf16)
    l_fp32 = compute_static_ledger(q4, p_fp32)
    assert 15.65 <= l_bf16.resident_steady_bytes / GIB <= 15.95
    assert l_fp32.y2_master == 2 * l_bf16.y1_weight
    assert l_fp32.y3_optimizer == 2 * l_bf16.y3_optimizer
