"""Open-source HF config.json + static Python AST modeling source inspector."""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .schema import BufferSpec, LayerSpec, ModelSpec, ParameterSpec


@dataclass(frozen=True)
class SourceInspectionResult:
    source_path: str
    config_overrides: Dict[str, int]
    module_classes: Tuple[str, ...]
    detected_features: Tuple[str, ...]
    parameter_hints: Tuple[str, ...]


def _eval_int_ast(node: ast.AST) -> Optional[int]:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return int(node.value)
    if isinstance(node, ast.UnaryOp):
        val = _eval_int_ast(node.operand)
        if val is None:
            return None
        if isinstance(node.op, ast.UAdd):
            return val
        if isinstance(node.op, ast.USub):
            return -val
        return None
    if isinstance(node, ast.BinOp):
        left = _eval_int_ast(node.left)
        right = _eval_int_ast(node.right)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.FloorDiv) and right != 0:
            return left // right
    return None


def _attr_chain(node: ast.AST) -> Optional[List[str]]:
    parts: List[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        parts.reverse()
        return parts
    return None


def inspect_modeling_source(source_path: Path) -> SourceInspectionResult:
    """Inspect modeling_*.py purely via Python AST without importing or executing it."""
    text = Path(source_path).read_text(encoding="utf-8")
    tree = ast.parse(text, filename=str(source_path))

    overrides: Dict[str, int] = {}
    classes: List[str] = []
    features: set[str] = set()
    param_hints: List[str] = []

    watched_keys = {
        "num_experts",
        "num_hidden_layers",
        "ngram_vocab_size_base",
        "hidden_size",
        "vocab_size",
        "hc_count",
        "moe_intermediate_size",
        "num_experts_per_tok",
    }

    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            classes.append(node.name)
            if "rmsnorm" in node.name.lower():
                src_seg = ast.get_source_segment(text, node) or ""
                if ".float()" in src_seg or "float32" in src_seg:
                    features.add("rmsnorm_fp32_upcast")

        elif isinstance(node, ast.Assign):
            val = _eval_int_ast(node.value)
            if val is not None:
                for tgt in node.targets:
                    chain = _attr_chain(tgt)
                    if chain and chain[-1] in watched_keys:
                        # Record dotted suffix like text_config.num_experts or bare key
                        if "text_config" in chain:
                            idx = chain.index("text_config")
                            key = ".".join(chain[idx:])
                        else:
                            key = chain[-1]
                        overrides[key] = val

        elif isinstance(node, ast.Call):
            chain = _attr_chain(node.func)
            fname = chain[-1] if chain else ""
            if fname in ("grouped_matmul", "npu_grouped_matmul", "gmm"):
                features.add("grouped_matmul")
            if "chunk_gated_delta_rule" in fname or "gated_delta" in fname:
                features.add("gated_delta_rule")
            if "chunkloss" in fname.lower() or "chunk_loss" in fname.lower():
                features.add("chunked_loss")
            if "checkpoint" in fname.lower():
                features.add("gradient_checkpointing")
            if fname in ("Linear", "Embedding", "Conv1d", "Conv2d", "Parameter", "register_buffer"):
                param_hints.append(fname)

        elif isinstance(node, ast.Name):
            if node.id in ("hc_count", "hyper_connection"):
                features.add("hyper_connection")

    return SourceInspectionResult(
        source_path=str(source_path),
        config_overrides=overrides,
        module_classes=tuple(classes),
        detected_features=tuple(sorted(features)),
        parameter_hints=tuple(sorted(set(param_hints))),
    )


def _apply_overrides(cfg: Dict[str, Any], overrides: Dict[str, int]) -> Tuple[Dict[str, Any], List[str]]:
    applied: List[str] = []
    out = json.loads(json.dumps(cfg))
    for k, v in overrides.items():
        if k.startswith("text_config.") and isinstance(out.get("text_config"), dict):
            subk = k.split(".", 1)[1]
            old = out["text_config"].get(subk)
            out["text_config"][subk] = v
            applied.append(f"text_config.{subk}: {old} -> {v}")
        elif isinstance(out.get("text_config"), dict) and k in out["text_config"]:
            old = out["text_config"].get(k)
            out["text_config"][k] = v
            applied.append(f"text_config.{k}: {old} -> {v}")
        elif k in out:
            old = out.get(k)
            out[k] = v
            applied.append(f"{k}: {old} -> {v}")
        elif isinstance(out.get("text_config"), dict):
            out["text_config"][k] = v
            applied.append(f"text_config.{k}: None -> {v}")
        else:
            out[k] = v
            applied.append(f"{k}: None -> {v}")
    return out, applied


def _pos(d: Dict[str, Any], key: str, default: Optional[int] = None) -> int:
    val = d.get(key, default)
    if type(val) is not int or val <= 0:
        raise ValueError(f"Missing or non-positive integer {key!r} in model config")
    return val


def _build_resnet_spec(raw: Dict[str, Any], name: str) -> ModelSpec:
    layers_cfg = tuple(raw.get("block_layers", [3, 4, 6, 3]))
    num_classes = _pos(raw, "num_classes", 10)
    input_shape = tuple(raw.get("input_shape", [1, 3, 244, 244]))
    params: List[ParameterSpec] = []
    buffers: List[BufferSpec] = []

    def add_p(pname: str, group: str, shape: Tuple[int, ...], role: str = "conv") -> None:
        params.append(ParameterSpec(pname, group, shape, "fp32", role))

    def add_bn(prefix: str, group: str, c: int) -> None:
        add_p(f"{prefix}.weight", group, (c,), "norm")
        add_p(f"{prefix}.bias", group, (c,), "norm")
        buffers.append(BufferSpec(f"{prefix}.running_mean", group, (c,), "fp32"))
        buffers.append(BufferSpec(f"{prefix}.running_var", group, (c,), "fp32"))
        buffers.append(BufferSpec(f"{prefix}.num_batches_tracked", group, (1,), "int64"))

    add_p("conv1.weight", "stem", (64, 3, 7, 7), "conv")
    add_bn("bn1", "stem", 64)

    inplanes = 64
    planes_list = (64, 128, 256, 512)
    strides = (1, 2, 2, 2)
    layer_specs: List[LayerSpec] = []
    block_idx = 0
    for s_idx, (planes, blocks, stride) in enumerate(zip(planes_list, layers_cfg, strides), start=1):
        out_c = planes * 4
        for b in range(blocks):
            prefix = f"layer{s_idx}.{b}"
            group = prefix
            add_p(f"{prefix}.conv1.weight", group, (planes, inplanes, 1, 1), "conv")
            add_bn(f"{prefix}.bn1", group, planes)
            add_p(f"{prefix}.conv2.weight", group, (planes, planes, 3, 3), "conv")
            add_bn(f"{prefix}.bn2", group, planes)
            add_p(f"{prefix}.conv3.weight", group, (out_c, planes, 1, 1), "conv")
            add_bn(f"{prefix}.bn3", group, out_c)
            if b == 0 and (stride != 1 or inplanes != out_c):
                add_p(f"{prefix}.downsample.0.weight", group, (out_c, inplanes, 1, 1), "conv")
                add_bn(f"{prefix}.downsample.1", group, out_c)
            inplanes = out_c
            layer_specs.append(
                LayerSpec(
                    index=block_idx,
                    kind="resnet_block",
                    attention_type="none",
                    has_moe=False,
                    num_experts=0,
                    top_k=0,
                    hc_count=1,
                    norm_fp32_upcast=False,
                    attn_output_gate=False,
                    q_dim=0,
                    kv_dim=0,
                    v_dim=0,
                    ffn_dim=out_c,
                    moe_ffn_dim=0,
                    shared_expert_ffn_dim=0,
                )
            )
            block_idx += 1

    add_p("fc.weight", "fc", (num_classes, 512 * 4), "fc")
    add_p("fc.bias", "fc", (num_classes,), "fc")

    return ModelSpec(
        name=name,
        model_type="resnet",
        architecture_family="resnet",
        hidden_size=512 * 4,
        vocab_size=num_classes,
        num_layers=len(layer_specs),
        tie_word_embeddings=False,
        layers=tuple(layer_specs),
        parameters=tuple(params),
        buffers=tuple(buffers),
        num_classes=num_classes,
        input_shape=input_shape,
    )


def _build_simple_transformer(raw: Dict[str, Any], name: str) -> ModelSpec:
    d = _pos(raw, "hidden_size", 384)
    heads = _pos(raw, "num_attention_heads", 6)
    num_layers = _pos(raw, "num_hidden_layers", 4)
    ff = _pos(raw, "intermediate_size", 4 * d)
    vocab = int(raw.get("vocab_size", 0))
    tie = bool(raw.get("tie_word_embeddings", False))
    params: List[ParameterSpec] = []
    layers: List[LayerSpec] = []

    if vocab > 0:
        params.append(ParameterSpec("model.embed_tokens.weight", "embedding", (vocab, d), "fp32", "embed", tp_axis="col"))

    for i in range(num_layers):
        grp = f"layer.{i}"
        params.extend([
            ParameterSpec(f"layers.{i}.attn.in_proj_weight", grp, (3 * d, d), "fp32", "attn", tp_axis="col"),
            ParameterSpec(f"layers.{i}.attn.in_proj_bias", grp, (3 * d,), "fp32", "attn", tp_axis="col"),
            ParameterSpec(f"layers.{i}.attn.out_proj.weight", grp, (d, d), "fp32", "attn", tp_axis="row"),
            ParameterSpec(f"layers.{i}.attn.out_proj.bias", grp, (d,), "fp32", "attn", tp_axis=None),
            ParameterSpec(f"layers.{i}.ln1.weight", grp, (d,), "fp32", "norm"),
            ParameterSpec(f"layers.{i}.ln1.bias", grp, (d,), "fp32", "norm"),
            ParameterSpec(f"layers.{i}.ln2.weight", grp, (d,), "fp32", "norm"),
            ParameterSpec(f"layers.{i}.ln2.bias", grp, (d,), "fp32", "norm"),
            ParameterSpec(f"layers.{i}.ff.0.weight", grp, (ff, d), "fp32", "mlp", tp_axis="col"),
            ParameterSpec(f"layers.{i}.ff.0.bias", grp, (ff,), "fp32", "mlp", tp_axis="col"),
            ParameterSpec(f"layers.{i}.ff.2.weight", grp, (d, ff), "fp32", "mlp", tp_axis="row"),
            ParameterSpec(f"layers.{i}.ff.2.bias", grp, (d,), "fp32", "mlp", tp_axis=None),
        ])
        layers.append(
            LayerSpec(
                index=i,
                kind="simple_transformer",
                attention_type="full",
                has_moe=False,
                num_experts=0,
                top_k=0,
                hc_count=1,
                norm_fp32_upcast=False,
                attn_output_gate=False,
                q_dim=d,
                kv_dim=d,
                v_dim=d,
                ffn_dim=ff,
                moe_ffn_dim=0,
                shared_expert_ffn_dim=0,
                mlp_type="gelu_2proj",
                num_attention_heads=heads,
                num_key_value_heads=heads,
            )
        )

    if vocab > 0:
        params.append(
            ParameterSpec(
                "lm_head.weight",
                "lm_head",
                (vocab, d),
                "fp32",
                "head",
                tied_to="model.embed_tokens.weight" if tie else None,
                tp_axis="col",
            )
        )

    return ModelSpec(
        name=name,
        model_type="simple_transformer",
        architecture_family="simple_transformer",
        hidden_size=d,
        vocab_size=vocab,
        num_layers=num_layers,
        tie_word_embeddings=tie,
        layers=tuple(layers),
        parameters=tuple(params),
        buffers=(),
    )


def _add_vision_tower(
    params: List[ParameterSpec],
    vision_cfg: Dict[str, Any],
    text_hidden: int,
    dtype: str,
) -> Tuple[int, int]:
    v_depth = int(vision_cfg.get("depth", 27))
    v_h = int(vision_cfg.get("hidden_size", 1152))
    v_inter = int(vision_cfg.get("intermediate_size", 4304))
    out_h = int(vision_cfg.get("out_hidden_size", text_hidden))
    patch = int(vision_cfg.get("patch_size", 16))
    t_patch = int(vision_cfg.get("temporal_patch_size", 2))
    in_ch = int(vision_cfg.get("in_channels", 3))
    num_pos = int(vision_cfg.get("num_position_embeddings", 2304))
    spatial_merge = int(vision_cfg.get("spatial_merge_size", 2))

    params.append(ParameterSpec("visual.patch_embed.proj.weight", "vision.stem", (v_h, in_ch, t_patch, patch, patch), dtype, "vision"))
    params.append(ParameterSpec("visual.patch_embed.proj.bias", "vision.stem", (v_h,), dtype, "vision"))
    params.append(ParameterSpec("visual.pos_embed.weight", "vision.stem", (num_pos, v_h), dtype, "vision"))
    for i in range(v_depth):
        vgrp = f"vision.block.{i}"
        params.extend([
            ParameterSpec(f"visual.blocks.{i}.norm1.weight", vgrp, (v_h,), dtype, "vision"),
            ParameterSpec(f"visual.blocks.{i}.norm1.bias", vgrp, (v_h,), dtype, "vision"),
            ParameterSpec(f"visual.blocks.{i}.attn.qkv.weight", vgrp, (3 * v_h, v_h), dtype, "vision"),
            ParameterSpec(f"visual.blocks.{i}.attn.qkv.bias", vgrp, (3 * v_h,), dtype, "vision"),
            ParameterSpec(f"visual.blocks.{i}.attn.proj.weight", vgrp, (v_h, v_h), dtype, "vision"),
            ParameterSpec(f"visual.blocks.{i}.attn.proj.bias", vgrp, (v_h,), dtype, "vision"),
            ParameterSpec(f"visual.blocks.{i}.norm2.weight", vgrp, (v_h,), dtype, "vision"),
            ParameterSpec(f"visual.blocks.{i}.norm2.bias", vgrp, (v_h,), dtype, "vision"),
            ParameterSpec(f"visual.blocks.{i}.mlp.linear_fc1.weight", vgrp, (v_inter, v_h), dtype, "vision"),
            ParameterSpec(f"visual.blocks.{i}.mlp.linear_fc1.bias", vgrp, (v_inter,), dtype, "vision"),
            ParameterSpec(f"visual.blocks.{i}.mlp.linear_fc2.weight", vgrp, (v_h, v_inter), dtype, "vision"),
            ParameterSpec(f"visual.blocks.{i}.mlp.linear_fc2.bias", vgrp, (v_h,), dtype, "vision"),
        ])
    merged = v_h * (spatial_merge ** 2)
    params.extend([
        ParameterSpec("visual.merger.norm.weight", "vision.merger", (v_h,), dtype, "vision"),
        ParameterSpec("visual.merger.norm.bias", "vision.merger", (v_h,), dtype, "vision"),
        ParameterSpec("visual.merger.linear_fc1.weight", "vision.merger", (merged, merged), dtype, "vision"),
        ParameterSpec("visual.merger.linear_fc1.bias", "vision.merger", (merged,), dtype, "vision"),
        ParameterSpec("visual.merger.linear_fc2.weight", "vision.merger", (out_h, merged), dtype, "vision"),
        ParameterSpec("visual.merger.linear_fc2.bias", "vision.merger", (out_h,), dtype, "vision"),
    ])
    return v_depth, v_h


def load_model_spec(
    config_path: Path,
    source_path: Optional[Path] = None,
    apply_source_overrides: bool = True,
) -> ModelSpec:
    """Parse an open-source model config.json (+ optional modeling_*.py AST inspection)."""
    raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
    name = Path(config_path).stem

    src_overrides: List[str] = []
    src_features: Tuple[str, ...] = ()
    if source_path is not None:
        insp = inspect_modeling_source(source_path)
        src_features = insp.detected_features
        if apply_source_overrides and insp.config_overrides:
            raw, src_overrides = _apply_overrides(raw, insp.config_overrides)

    top_type = str(raw.get("model_type", "")).lower()
    if top_type == "resnet":
        return _build_resnet_spec(raw, name)
    if top_type == "simple_transformer":
        return _build_simple_transformer(raw, name)

    tc = raw.get("text_config", raw)
    model_type = str(tc.get("model_type", top_type)).lower()
    vision_cfg = raw.get("vision_config")

    h = _pos(tc, "hidden_size")
    v = _pos(tc, "vocab_size")
    num_layers = _pos(tc, "num_hidden_layers")
    n_heads = _pos(tc, "num_attention_heads")
    n_kv = _pos(tc, "num_key_value_heads", n_heads)
    head_dim = int(tc.get("head_dim", h // n_heads))
    tie = bool(raw.get("tie_word_embeddings", tc.get("tie_word_embeddings", False)))
    dtype = "bf16"

    hc_count = int(tc.get("hc_count", 1))
    is_qwen4 = model_type.startswith("qwen4") or hc_count > 1
    is_qwen35 = model_type.startswith("qwen3_5")
    is_mla = model_type in ("deepseek_v2", "deepseek_v3", "deepseek_v4") or ("kv_lora_rank" in tc)
    is_hybrid = is_qwen4 or is_qwen35 or isinstance(tc.get("layer_types"), list)

    raw_types = tc.get("layer_types")
    if isinstance(raw_types, list) and len(raw_types) >= num_layers:
        layer_types = [
            "linear" if "linear" in str(t) else "full"
            for t in raw_types[:num_layers]
        ]
    elif is_mla:
        layer_types = ["mla"] * num_layers
    elif is_hybrid:
        interval = int(tc.get("full_attention_interval", 4))
        layer_types = ["full" if (i + 1) % interval == 0 else "linear" for i in range(num_layers)]
    else:
        layer_types = ["full"] * num_layers

    num_experts = int(tc.get("num_experts", tc.get("n_routed_experts", tc.get("num_local_experts", 0))))
    top_k = int(tc.get("num_experts_per_tok", 0))
    moe_inter = int(tc.get("moe_intermediate_size", 0))
    n_shared = int(tc.get("n_shared_experts", 0))
    shared_inter = int(tc.get("shared_expert_intermediate_size", n_shared * moe_inter))
    dense_inter = int(tc.get("intermediate_size", moe_inter or (4 * h)))
    first_k_dense = int(tc.get("first_k_dense_replace", 0))

    q_lora_rank = int(tc.get("q_lora_rank") or 0)
    kv_lora_rank = int(tc.get("kv_lora_rank") or 0)
    qk_nope_dim = int(tc.get("qk_nope_head_dim", 128))
    qk_rope_dim = int(tc.get("qk_rope_head_dim", 64))
    v_head_dim_mla = int(tc.get("v_head_dim", 128))

    attn_output_gate = bool(tc.get("attn_output_gate", is_qwen35 or is_qwen4))
    attn_bias = bool(tc.get("attention_bias", model_type == "qwen2"))
    mlp_bias = bool(tc.get("mlp_bias", False))
    has_qk_norm = model_type in ("qwen3", "qwen3_moe", "qwen3_5", "qwen3_5_text", "qwen4_moe", "qwen4_moe_text")

    lin_k_heads = int(tc.get("linear_num_key_heads", n_heads))
    lin_k_hdim = int(tc.get("linear_key_head_dim", 128))
    lin_v_heads = int(tc.get("linear_num_value_heads", 32))
    lin_v_hdim = int(tc.get("linear_value_head_dim", 128))
    lin_conv_k = int(tc.get("linear_conv_kernel_dim", 4))
    lin_k_dim = lin_k_heads * lin_k_hdim
    lin_v_dim = lin_v_heads * lin_v_hdim

    norm_fp32_upcast = (
        "rmsnorm_fp32_upcast" in src_features
        or model_type.startswith("qwen")
    )

    params: List[ParameterSpec] = []
    buffers: List[BufferSpec] = []
    layers: List[LayerSpec] = []

    has_vision = isinstance(vision_cfg, dict)
    v_depth, v_h = (0, 0)
    if has_vision:
        v_depth, v_h = _add_vision_tower(params, vision_cfg, h, dtype)

    # Host-side PLE N-gram table if present (Qwen4)
    ngram_vocab = int(tc.get("ngram_vocab_size_base", 0))
    if ngram_vocab > 0:
        params.append(
            ParameterSpec(
                "model.ple_ngram.weight",
                "ple_ngram",
                (ngram_vocab, h),
                dtype,
                "aux",
                host_only=True,
            )
        )

    params.append(ParameterSpec("model.embed_tokens.weight", "embedding", (v, h), dtype, "embed", tp_axis="col"))

    # RoPE inv_freq buffer (non-persistent in transformers 4.x/5.x, tiny, keep 1 representative buffer)
    rope_dim = int(head_dim * float(tc.get("rope_parameters", {}).get("partial_rotary_factor", 1.0)))
    buffers.append(BufferSpec("model.rotary_emb.inv_freq", "embedding", (max(1, rope_dim // 2),), "fp32", persistent=True))

    q_out = n_heads * head_dim * (2 if attn_output_gate else 1)
    kv_out = n_kv * head_dim
    o_in = n_heads * head_dim

    for i, ltype in enumerate(layer_types):
        grp = f"layer.{i}"
        layer_has_moe = num_experts > 0 and i >= first_k_dense
        norm_width = h * hc_count if hc_count > 1 else h

        params.append(ParameterSpec(f"layers.{i}.input_layernorm.weight", grp, (norm_width,), dtype, "norm"))
        params.append(ParameterSpec(f"layers.{i}.post_attention_layernorm.weight", grp, (norm_width,), dtype, "norm"))

        if ltype == "linear":
            qkv_dim = 2 * lin_k_dim + lin_v_dim
            params.extend([
                ParameterSpec(f"layers.{i}.linear_attn.in_proj_qkv.weight", grp, (qkv_dim, h), dtype, "attn", tp_axis="col"),
                ParameterSpec(f"layers.{i}.linear_attn.in_proj_z.weight", grp, (lin_v_dim, h), dtype, "attn", tp_axis="col"),
                ParameterSpec(f"layers.{i}.linear_attn.out_proj.weight", grp, (h, lin_v_dim), dtype, "attn", tp_axis="row"),
                ParameterSpec(f"layers.{i}.linear_attn.in_proj_b.weight", grp, (lin_v_heads, h), dtype, "attn"),
                ParameterSpec(f"layers.{i}.linear_attn.in_proj_a.weight", grp, (lin_v_heads, h), dtype, "attn"),
                ParameterSpec(f"layers.{i}.linear_attn.conv1d.weight", grp, (qkv_dim, 1, lin_conv_k), dtype, "attn"),
                ParameterSpec(f"layers.{i}.linear_attn.norm.weight", grp, (lin_v_hdim,), dtype, "norm"),
                ParameterSpec(f"layers.{i}.linear_attn.dt_bias", grp, (lin_v_heads,), dtype, "attn"),
                ParameterSpec(f"layers.{i}.linear_attn.A_log", grp, (lin_v_heads,), dtype, "attn"),
            ])
        elif ltype == "mla":
            qk_hdim = qk_nope_dim + qk_rope_dim
            if q_lora_rank > 0:
                params.extend([
                    ParameterSpec(f"layers.{i}.self_attn.q_a_proj.weight", grp, (q_lora_rank, h), dtype, "attn"),
                    ParameterSpec(f"layers.{i}.self_attn.q_a_layernorm.weight", grp, (q_lora_rank,), dtype, "norm"),
                    ParameterSpec(f"layers.{i}.self_attn.q_b_proj.weight", grp, (n_heads * qk_hdim, q_lora_rank), dtype, "attn", tp_axis="col"),
                ])
            else:
                params.append(ParameterSpec(f"layers.{i}.self_attn.q_proj.weight", grp, (n_heads * qk_hdim, h), dtype, "attn", tp_axis="col"))
            params.extend([
                ParameterSpec(f"layers.{i}.self_attn.kv_a_proj_with_mqa.weight", grp, (kv_lora_rank + qk_rope_dim, h), dtype, "attn"),
                ParameterSpec(f"layers.{i}.self_attn.kv_a_layernorm.weight", grp, (kv_lora_rank,), dtype, "norm"),
                ParameterSpec(f"layers.{i}.self_attn.kv_b_proj.weight", grp, (n_heads * (qk_nope_dim + v_head_dim_mla), kv_lora_rank), dtype, "attn", tp_axis="col"),
                ParameterSpec(f"layers.{i}.self_attn.o_proj.weight", grp, (h, n_heads * v_head_dim_mla), dtype, "attn", tp_axis="row"),
            ])
        else:
            params.extend([
                ParameterSpec(f"layers.{i}.self_attn.q_proj.weight", grp, (q_out, h), dtype, "attn", tp_axis="col"),
                ParameterSpec(f"layers.{i}.self_attn.k_proj.weight", grp, (kv_out, h), dtype, "attn", tp_axis="col"),
                ParameterSpec(f"layers.{i}.self_attn.v_proj.weight", grp, (kv_out, h), dtype, "attn", tp_axis="col"),
                ParameterSpec(f"layers.{i}.self_attn.o_proj.weight", grp, (h, o_in), dtype, "attn", tp_axis="row"),
            ])
            if attn_bias:
                params.extend([
                    ParameterSpec(f"layers.{i}.self_attn.q_proj.bias", grp, (q_out,), dtype, "attn", tp_axis="col"),
                    ParameterSpec(f"layers.{i}.self_attn.k_proj.bias", grp, (kv_out,), dtype, "attn", tp_axis="col"),
                    ParameterSpec(f"layers.{i}.self_attn.v_proj.bias", grp, (kv_out,), dtype, "attn", tp_axis="col"),
                ])
            if has_qk_norm:
                params.extend([
                    ParameterSpec(f"layers.{i}.self_attn.q_norm.weight", grp, (head_dim,), dtype, "norm"),
                    ParameterSpec(f"layers.{i}.self_attn.k_norm.weight", grp, (head_dim,), dtype, "norm"),
                ])
            if is_qwen4:
                # QSA indexer weights (compact projections)
                qsa_dim = int(tc.get("qsa_index_dim", 64))
                params.extend([
                    ParameterSpec(f"layers.{i}.self_attn.indexer.wq.weight", grp, (qsa_dim, h), dtype, "attn"),
                    ParameterSpec(f"layers.{i}.self_attn.indexer.wk.weight", grp, (qsa_dim, h), dtype, "attn"),
                    ParameterSpec(f"layers.{i}.self_attn.indexer.weights_proj.weight", grp, (n_heads, h), dtype, "attn"),
                ])

        if hc_count > 1:
            # Hyper-Connection & per-layer embedding gate/projection weights (~16 MiB total per layer)
            hc_dim = int(tc.get("hc_proj_dim", 256))
            params.extend([
                ParameterSpec(f"layers.{i}.hc_attn.weight", grp, (2 * h * hc_count, hc_dim), dtype, "aux"),
                ParameterSpec(f"layers.{i}.hc_mlp.weight", grp, (2 * h * hc_count, hc_dim), dtype, "aux"),
                ParameterSpec(f"layers.{i}.ple_gate.weight", grp, (hc_dim, h), dtype, "aux"),
            ])

        if layer_has_moe:
            params.append(ParameterSpec(f"layers.{i}.mlp.gate.weight", grp, (num_experts, h), dtype, "mlp"))
            params.append(
                ParameterSpec(
                    f"layers.{i}.mlp.experts.gate_up_proj",
                    grp,
                    (num_experts, 2 * moe_inter, h),
                    dtype,
                    "expert",
                    tp_axis="col",
                    is_expert=True,
                )
            )
            params.append(
                ParameterSpec(
                    f"layers.{i}.mlp.experts.down_proj",
                    grp,
                    (num_experts, h, moe_inter),
                    dtype,
                    "expert",
                    tp_axis="row",
                    is_expert=True,
                )
            )
            if shared_inter > 0:
                params.extend([
                    ParameterSpec(f"layers.{i}.mlp.shared_expert.gate_proj.weight", grp, (shared_inter, h), dtype, "mlp", tp_axis="col"),
                    ParameterSpec(f"layers.{i}.mlp.shared_expert.up_proj.weight", grp, (shared_inter, h), dtype, "mlp", tp_axis="col"),
                    ParameterSpec(f"layers.{i}.mlp.shared_expert.down_proj.weight", grp, (h, shared_inter), dtype, "mlp", tp_axis="row"),
                    ParameterSpec(f"layers.{i}.mlp.shared_expert_gate.weight", grp, (1, h), dtype, "mlp"),
                ])
        else:
            params.extend([
                ParameterSpec(f"layers.{i}.mlp.gate_proj.weight", grp, (dense_inter, h), dtype, "mlp", tp_axis="col"),
                ParameterSpec(f"layers.{i}.mlp.up_proj.weight", grp, (dense_inter, h), dtype, "mlp", tp_axis="col"),
                ParameterSpec(f"layers.{i}.mlp.down_proj.weight", grp, (h, dense_inter), dtype, "mlp", tp_axis="row"),
            ])
            if mlp_bias:
                params.extend([
                    ParameterSpec(f"layers.{i}.mlp.gate_proj.bias", grp, (dense_inter,), dtype, "mlp", tp_axis="col"),
                    ParameterSpec(f"layers.{i}.mlp.up_proj.bias", grp, (dense_inter,), dtype, "mlp", tp_axis="col"),
                    ParameterSpec(f"layers.{i}.mlp.down_proj.bias", grp, (h,), dtype, "mlp", tp_axis=None),
                ])

        layers.append(
            LayerSpec(
                index=i,
                kind="hybrid_" + ltype if is_hybrid else "transformer",
                attention_type=ltype,
                has_moe=layer_has_moe,
                num_experts=num_experts if layer_has_moe else 0,
                top_k=top_k if layer_has_moe else 0,
                hc_count=hc_count,
                norm_fp32_upcast=norm_fp32_upcast,
                attn_output_gate=attn_output_gate,
                q_dim=(n_heads * (qk_nope_dim + qk_rope_dim)) if ltype == "mla" else o_in,
                kv_dim=(kv_lora_rank + qk_rope_dim) if ltype == "mla" else kv_out,
                v_dim=(n_heads * v_head_dim_mla) if ltype == "mla" else (lin_v_dim if ltype == "linear" else kv_out),
                ffn_dim=dense_inter,
                moe_ffn_dim=moe_inter,
                shared_expert_ffn_dim=shared_inter,
                linear_k_dim=lin_k_dim if ltype == "linear" else 0,
                linear_v_dim=lin_v_dim if ltype == "linear" else 0,
                linear_conv_k=lin_conv_k,
                norm_count=2,
                qsa_index_dim=int(tc.get("qsa_index_dim", 64)) if (is_qwen4 and ltype == "full") else 0,
                q_lora_rank=q_lora_rank if ltype == "mla" else 0,
                kv_lora_rank=kv_lora_rank if ltype == "mla" else 0,
                num_attention_heads=n_heads,
                num_key_value_heads=n_kv,
            )
        )

    params.append(ParameterSpec("model.norm.weight", "norm", (h,), dtype, "norm"))
    params.append(
        ParameterSpec(
            "lm_head.weight",
            "lm_head",
            (v, h),
            dtype,
            "head",
            tied_to="model.embed_tokens.weight" if tie else None,
            tp_axis="col",
        )
    )

    arch_family = "hybrid_moe" if is_hybrid and num_experts > 0 else ("hybrid" if is_hybrid else "transformer")
    return ModelSpec(
        name=name,
        model_type=model_type or "transformer",
        architecture_family=arch_family,
        hidden_size=h,
        vocab_size=v,
        num_layers=num_layers,
        tie_word_embeddings=tie,
        layers=tuple(layers),
        parameters=tuple(params),
        buffers=tuple(buffers),
        has_vision=has_vision,
        vision_layers=v_depth,
        vision_hidden=v_h,
        hc_count=hc_count,
        source_overrides=tuple(src_overrides),
        source_features=src_features,
    )
