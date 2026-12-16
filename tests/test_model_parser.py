"""Tests for HF config.json parsing and AST modeling_*.py source inspection."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mempred import (  # noqa: E402
    TrainingPlan,
    inspect_modeling_source,
    load_model_spec,
    run_prediction,
    verify_model_spec_against_safetensors,
)


def test_parse_all_open_source_model_configs():
    q2 = load_model_spec(ROOT / "configs" / "models" / "qwen2.5_0.5b.json")
    assert q2.num_layers == 24 and q2.tie_word_embeddings is True

    q3 = load_model_spec(ROOT / "configs" / "models" / "qwen3_8b.json")
    assert q3.num_layers == 36 and q3.hidden_size == 4096

    q3moe = load_model_spec(ROOT / "configs" / "models" / "qwen3_30b_a3b.json")
    assert q3moe.num_layers == 48 and q3moe.layers[0].num_experts == 128

    l3 = load_model_spec(ROOT / "configs" / "models" / "llama3_8b.json")
    assert l3.num_layers == 32 and l3.tie_word_embeddings is False

    q4 = load_model_spec(ROOT / "configs" / "models" / "qwen4_moe_64e.json")
    assert q4.num_layers == 40 and q4.hc_count == 4 and q4.has_vision is True
    assert sum(1 for l in q4.layers if l.attention_type == "linear") == 30
    assert sum(1 for l in q4.layers if l.attention_type == "full") == 10

    r50 = load_model_spec(ROOT / "configs" / "models" / "resnet50.json")
    assert len(r50.parameters) == 161
    assert len(r50.buffers) == 159
    total_bytes = sum(p.numel * 4 for p in r50.parameters) + sum(b.numel * (8 if b.dtype == "int64" else 4) for b in r50.buffers)
    assert total_bytes == 94_326_992

    t4 = load_model_spec(ROOT / "configs" / "models" / "transformer_4l_demo.json")
    assert t4.num_layers == 4 and t4.layers[0].mlp_type == "gelu_2proj"


def test_ast_source_inspector_detects_overwrites_and_features(tmp_path: Path):
    modeling_py = tmp_path / "modeling_qwen4_moe.py"
    modeling_py.write_text(
        """
class Qwen4MoeRMSNorm:
    def forward(self, x):
        return self._norm(x.float()).type_as(x)

def overwrite_transformer_config(config):
    config.text_config.num_experts = 64
    config.text_config.ngram_vocab_size_base = 10000000 // 2

def moe_forward(x):
    hc_count = 4
    y = npu_grouped_matmul(x)
    return torch_chunk_gated_delta_rule(y)
""",
        encoding="utf-8",
    )
    insp = inspect_modeling_source(modeling_py)
    assert insp.config_overrides["text_config.num_experts"] == 64
    assert insp.config_overrides["text_config.ngram_vocab_size_base"] == 5_000_000
    assert "rmsnorm_fp32_upcast" in insp.detected_features
    assert "grouped_matmul" in insp.detected_features
    assert "gated_delta_rule" in insp.detected_features
    assert "hyper_connection" in insp.detected_features

    # Apply source override onto 256E official config -> automatically resolves to 64E + 5M PLE
    spec = load_model_spec(ROOT / "configs" / "models" / "qwen4_35b_a3b_256e.json", source_path=modeling_py)
    assert spec.layers[0].num_experts == 64
    ple = next(p for p in spec.parameters if p.module_group == "ple_ngram")
    assert ple.shape[0] == 5_000_000
    assert any("num_experts: 256 -> 64" in o for o in spec.source_overrides)


def test_deepseek_v3_mla_parsing_and_predictions():
    ds = load_model_spec(ROOT / "configs" / "models" / "deepseek_v3_4l_demo.json")
    assert ds.num_layers == 4
    assert all(l.attention_type == "mla" for l in ds.layers)
    assert ds.layers[0].has_moe is False
    assert ds.layers[1].has_moe is True
    assert ds.layers[1].q_lora_rank == 512 and ds.layers[1].kv_lora_rank == 512
    assert ds.layers[1].num_attention_heads == 16

    for attn_impl in ("flash", "eager"):
        plan = TrainingPlan(
            world_size=2,
            fsdp_size=2,
            micro_batch_size=1,
            sequence_length=256,
            attention_impl=attn_impl,
            activation_checkpointing="full_layer",
            loss_impl="chunked_cce",
            optimizer="adamw_fused",
        )
        res = run_prediction(ds, plan)
        assert res.event_table[-1]["after_bytes"] == res.static_ledger.resident_steady_bytes
        if attn_impl == "flash":
            assert any("mla.flash" in r["op"] for r in res.event_table)
        else:
            assert any("mla.softmax" in r["op"] for r in res.event_table)
            assert any("attention.softmax.backward" in r["op"] for r in res.event_table)


def test_heldout_dense_exact_heads_and_parameters():
    expected = {
        "Qwen2.5-0.5B": (14, 2, 494_032_768),
        "Qwen3-0.6B": (16, 8, 596_049_920),
        "SmolLM2-360M": (15, 5, 361_821_120),
        "TinyLlama-1.1B-Chat-v1.0": (32, 4, 1_100_048_384),
        "Qwen2.5-7B-Instruct": (28, 4, 7_615_616_512),
        "Mistral-7B-v0.3": (32, 8, 7_248_023_552),
    }
    for name, (heads, kv_heads, params) in expected.items():
        spec = load_model_spec(ROOT / "configs" / "models" / "heldout" / f"{name}.json")
        assert spec.layers[0].num_attention_heads == heads
        assert spec.layers[0].num_key_value_heads == kv_heads
        assert spec.summary()["device_parameter_elements"] == params


def test_safetensors_header_verifier_single_and_sharded(tmp_path: Path):
    import json

    def _write_st(path: Path, tensors: dict[str, list[int]]) -> None:
        header = {k: {"dtype": "BF16", "shape": v, "data_offsets": [0, 0]} for k, v in tensors.items()}
        raw = json.dumps(header).encode("utf-8")
        path.write_bytes(len(raw).to_bytes(8, "little") + raw)

    q2 = load_model_spec(ROOT / "configs" / "models" / "heldout" / "Qwen2.5-0.5B.json")
    expected_total = q2.summary()["device_parameter_elements"]

    # Single-file exact match
    d_single = tmp_path / "single"
    d_single.mkdir()
    _write_st(d_single / "model.safetensors", {"whole_model.weight": [expected_total]})
    chk_ok = verify_model_spec_against_safetensors(q2, d_single)
    assert chk_ok["ok"] is True and chk_ok["delta_elements"] == 0

    # Sharded index match + mismatch detection
    d_shard = tmp_path / "sharded"
    d_shard.mkdir()
    part1 = expected_total // 2
    part2 = expected_total - part1
    _write_st(d_shard / "model-00001-of-00002.safetensors", {"a.weight": [part1]})
    _write_st(d_shard / "model-00002-of-00002.safetensors", {"b.weight": [part2]})
    (d_shard / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a.weight": "model-00001-of-00002.safetensors", "b.weight": "model-00002-of-00002.safetensors"}}),
        encoding="utf-8",
    )
    assert verify_model_spec_against_safetensors(q2, d_shard)["ok"] is True

    _write_st(d_shard / "model-00002-of-00002.safetensors", {"b.weight": [part2 + 7]})
    chk_bad = verify_model_spec_against_safetensors(q2, d_shard)
    assert chk_bad["ok"] is False and chk_bad["delta_elements"] == -7
