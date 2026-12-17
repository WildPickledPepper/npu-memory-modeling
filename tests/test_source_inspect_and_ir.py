"""Tests for AST source inspection, ModelGraphSpec IR, custom_op, and safetensors tools."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from mempred.engine import _simulate
from mempred import (  # noqa: E402
    ModelGraphBuilder,
    ModelGraphSpec,
    TrainingPlan,
    extract_manifest_from_safetensors,
    inspect_modeling_source,
    inspect_training_script,
    verify_manifest_against_safetensors,
)
from model_recipes import build_hf_causal_lm_graph  # noqa: E402


def test_ast_inspect_modeling_and_training_script(tmp_path: Path):
    modeling_py = tmp_path / "modeling_custom.py"
    modeling_py.write_text(
        """
class CustomRMSNorm:
    def forward(self, x):
        return self._norm(x.float()).type_as(x)

class CustomBlock:
    def __init__(self, config):
        self.proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.register_buffer("inv_freq", zeros(32), persistent=False)

    def forward(self, x):
        if x is not None:
            config.text_config.num_experts = 64
        y = npu_grouped_matmul(x)
        return torch_chunk_gated_delta_rule(y)
""",
        encoding="utf-8",
    )
    src_facts = inspect_modeling_source(modeling_py)
    assert src_facts.config_overrides["text_config.num_experts"] == 64
    assert "rmsnorm_fp32_upcast" in src_facts.forward_ops
    assert "grouped_matmul" in src_facts.forward_ops
    assert "gated_delta_rule" in src_facts.forward_ops
    assert any(m["kind"] == "Linear" for m in src_facts.init_modules)
    assert "hidden_size" in src_facts.config_keys_accessed

    train_py = tmp_path / "train.py"
    train_py.write_text(
        """
model = AutoModelForCausalLM.from_config(cfg, attn_implementation="eager", experts_implementation="eager")
fully_shard(model.lm_head, reshard_after_forward=True, offload_policy=CPUOffloadPolicy(pin_memory=True))
opt = torch.optim.AdamW(model.parameters(), lr=1e-5, foreach=True, fused=False)
loss = cross_entropy(logits.float(), labels)
del logits
loss.backward()
opt.zero_grad(set_to_none=True)
""",
        encoding="utf-8",
    )
    tr_facts = inspect_training_script(train_py)
    assert any("fully_shard" in c["call"] for c in tr_facts.framework_calls)
    assert any("AdamW" in c["call"] for c in tr_facts.optimizer_calls)
    assert "logits" in tr_facts.deleted_vars
    assert "cross_entropy" in tr_facts.detected_flags
    assert "zero_grad(set_to_none=True)" in tr_facts.detected_flags


def test_ir_repeat_dims_and_custom_op_conservation(tmp_path: Path):
    b = ModelGraphBuilder("custom_arch", dims={"B": 2, "S": 16, "H": 64})
    b.add_param("proj.weight", "block.0", (64, 64), dtype="bf16", role="attn")
    b.add_param("head.weight", "head", (32, 64), dtype="bf16", role="head")
    x = b.add_input("x_in", (2, 16, 64), dtype="bf16", requires_grad=True)
    lbl = b.add_input("labels", (2, 16), dtype="int64", requires_grad=False)
    with b.block("block.0", wrap_unit="block.0", checkpoint=True, inputs=(x,)):
        h = b.linear(x, "proj.weight", id="b0.proj")
        state_t, out_t = b.custom_op(
            inputs=(h,),
            outputs_spec=[
                {"name": "b0.state", "shape": [2, 4, 16, 16], "dtype": "fp32", "requires_grad": False},
                {"name": "b0.out", "shape": [2, 16, 64], "dtype": "compute", "requires_grad": True},
            ],
            save_inputs=(h,),
            save_outputs=("b0.state",),
            backward_temps=[
                {"name": "b0.dstate", "shape": [2, 4, 16, 16], "dtype": "fp32"},
            ],
            id="b0.scan",
        )
        _ = state_t
    with b.block("head", wrap_unit="head", inputs=(out_t,)):
        logits = b.linear(out_t, "head.weight", id="head.proj")
    with b.block("loss", wrap_unit=None, is_loss_block=True, inputs=(logits, lbl)):
        b.cross_entropy(logits, lbl, upcast_dtype="fp32", release_logits_before_backward=True, id="loss")

    spec = b.build()
    jpath = tmp_path / "custom.json"
    spec.to_json(jpath)
    reloaded = ModelGraphSpec.from_json(jpath)

    res = _simulate(
        reloaded,
        TrainingPlan(framework_profile="pytorch_2.x_single", world_size=1, fsdp_size=1, sharding_strategy="none"),
    )
    assert res.event_table[-1]["after_bytes"] == res.static_ledger.resident_steady_bytes
    assert res.steady_peak["reconciled_live_bytes"] == res.steady_peak["peak_bytes"]
    assert any("b0.scan" in r["op"] for r in res.event_table)


def test_safetensors_extract_and_per_tensor_verify(tmp_path: Path):
    def _write_st(path: Path, tensors: dict[str, list[int]]) -> None:
        header = {k: {"dtype": "BF16", "shape": v, "data_offsets": [0, 0]} for k, v in tensors.items()}
        raw = json.dumps(header).encode("utf-8")
        path.write_bytes(len(raw).to_bytes(8, "little") + raw)

    d_shard = tmp_path / "sharded"
    d_shard.mkdir()
    _write_st(d_shard / "model-00001-of-00002.safetensors", {"model.embed_tokens.weight": [100, 32], "model.layers.0.self_attn.q_proj.weight": [32, 32]})
    _write_st(d_shard / "model-00002-of-00002.safetensors", {"lm_head.weight": [100, 32]})
    (d_shard / "model.safetensors.index.json").write_text(
        json.dumps({
            "weight_map": {
                "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
                "model.layers.0.self_attn.q_proj.weight": "model-00001-of-00002.safetensors",
                "lm_head.weight": "model-00002-of-00002.safetensors",
            }
        }),
        encoding="utf-8",
    )

    manifest = extract_manifest_from_safetensors(d_shard, name="tiny_test")
    assert manifest.summary()["device_parameter_elements"] == 100 * 32 * 2 + 32 * 32
    chk_ok = verify_manifest_against_safetensors(manifest, d_shard)
    assert chk_ok["ok"] is True and chk_ok["shape_mismatches"] == []

    # Mutate shard tensor shape -> exact shape mismatch caught even if element count matches
    _write_st(d_shard / "model-00002-of-00002.safetensors", {"lm_head.weight": [32, 100]})
    chk_bad = verify_manifest_against_safetensors(manifest, d_shard)
    assert chk_bad["ok"] is False and len(chk_bad["shape_mismatches"]) == 1


def test_heldout_six_models_exact_parameters():
    expected = {
        "Qwen2.5-0.5B": 494_032_768,
        "Qwen3-0.6B": 596_049_920,
        "SmolLM2-360M": 361_821_120,
        "TinyLlama-1.1B-Chat-v1.0": 1_100_048_384,
        "Qwen2.5-7B-Instruct": 7_615_616_512,
        "Mistral-7B-v0.3": 7_248_023_552,
    }
    for name, params in expected.items():
        g = build_hf_causal_lm_graph(ROOT / "configs" / "models" / "heldout" / f"{name}.json", seq_len=128)
        assert g.manifest.summary()["device_parameter_elements"] == params
