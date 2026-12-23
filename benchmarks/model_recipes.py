"""Pure open-source ModelGraphSpec builders for benchmark suites (outside src/mempred/)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from mempred.ir import ModelGraphBuilder, ModelGraphSpec


def build_torchvision_resnet50_graph(config_path: Path) -> ModelGraphSpec:
    """Build exact torchvision ResNet50 ModelGraphSpec from config (no hardcoding inside src/mempred/)."""
    raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
    block_layers = tuple(int(x) for x in raw.get("block_layers", [3, 4, 6, 3]))
    num_classes = int(raw.get("num_classes", 10))
    in_shape = tuple(int(x) for x in raw.get("input_shape", [1, 3, 244, 244]))

    b = ModelGraphBuilder(Path(config_path).stem)
    b.add_source_file("torchvision/models/resnet.py")

    def add_bn_params(prefix: str, group: str, c: int) -> None:
        b.add_param(f"{prefix}.weight", group, (c,), dtype="fp32", role="norm")
        b.add_param(f"{prefix}.bias", group, (c,), dtype="fp32", role="norm")
        b.add_buffer(f"{prefix}.running_mean", group, (c,), dtype="fp32", persistent=True)
        b.add_buffer(f"{prefix}.running_var", group, (c,), dtype="fp32", persistent=True)
        b.add_buffer(f"{prefix}.num_batches_tracked", group, (1,), dtype="int64", persistent=True)

    b.add_param("conv1.weight", "stem", (64, 3, 7, 7), dtype="fp32", role="conv")
    add_bn_params("bn1", "stem", 64)

    inplanes = 64
    planes_list = (64, 128, 256, 512)
    strides = (1, 2, 2, 2)
    ds_blocks = set()
    for s_idx, (planes, cnt, stride) in enumerate(zip(planes_list, block_layers, strides), start=1):
        out_c = planes * 4
        for blk_i in range(cnt):
            pfx = f"layer{s_idx}.{blk_i}"
            b.add_param(f"{pfx}.conv1.weight", pfx, (planes, inplanes, 1, 1), dtype="fp32", role="conv")
            add_bn_params(f"{pfx}.bn1", pfx, planes)
            b.add_param(f"{pfx}.conv2.weight", pfx, (planes, planes, 3, 3), dtype="fp32", role="conv")
            add_bn_params(f"{pfx}.bn2", pfx, planes)
            b.add_param(f"{pfx}.conv3.weight", pfx, (out_c, planes, 1, 1), dtype="fp32", role="conv")
            add_bn_params(f"{pfx}.bn3", pfx, out_c)
            if blk_i == 0 and (stride != 1 or inplanes != out_c):
                b.add_param(f"{pfx}.downsample.0.weight", pfx, (out_c, inplanes, 1, 1), dtype="fp32", role="conv")
                add_bn_params(f"{pfx}.downsample.1", pfx, out_c)
                ds_blocks.add(pfx)
            inplanes = out_c

    b.add_param("fc.weight", "fc", (num_classes, 512 * 4), dtype="fp32", role="fc")
    b.add_param("fc.bias", "fc", (num_classes,), dtype="fp32", role="fc")

    x = b.add_input("step.input", in_shape, dtype="fp32", category="input", requires_grad=False, pinned_for_step=True)
    y_tgt = b.add_input("step.target", (in_shape[0], num_classes), dtype="fp32", category="input", requires_grad=False, pinned_for_step=True)

    def bn_call(prefix: str, inp: str) -> str:
        return b.batch_norm2d(
            inp,
            f"{prefix}.weight",
            f"{prefix}.bias",
            f"{prefix}.running_mean",
            f"{prefix}.running_var",
            f"{prefix}.num_batches_tracked",
            id=prefix,
        )

    with b.block("stem", wrap_unit="stem", inputs=(x,)):
        h = b.conv2d(x, "conv1.weight", stride=2, padding=3, id="conv1")
        h = bn_call("bn1", h)
        h = b.relu(h, inplace=True, id="relu")
        h = b.max_pool2d(h, kernel_size=3, stride=2, padding=1, id="maxpool")

    for s_idx, (_, cnt, stride) in enumerate(zip(planes_list, block_layers, strides), start=1):
        for blk_i in range(cnt):
            pfx = f"layer{s_idx}.{blk_i}"
            b_stride = stride if blk_i == 0 else 1
            with b.block(pfx, wrap_unit=pfx, inputs=(h,)):
                identity = h
                out = b.conv2d(h, f"{pfx}.conv1.weight", stride=1, padding=0, id=f"{pfx}.conv1")
                out = bn_call(f"{pfx}.bn1", out)
                out = b.relu(out, inplace=True, id=f"{pfx}.relu1")
                out = b.conv2d(out, f"{pfx}.conv2.weight", stride=b_stride, padding=1, id=f"{pfx}.conv2")
                out = bn_call(f"{pfx}.bn2", out)
                out = b.relu(out, inplace=True, id=f"{pfx}.relu2")
                out = b.conv2d(out, f"{pfx}.conv3.weight", stride=1, padding=0, id=f"{pfx}.conv3")
                out = bn_call(f"{pfx}.bn3", out)
                if pfx in ds_blocks:
                    identity = b.conv2d(h, f"{pfx}.downsample.0.weight", stride=b_stride, padding=0, id=f"{pfx}.downsample.0")
                    identity = bn_call(f"{pfx}.downsample.1", identity)
                out = b.add(out, identity, inplace=True, id=f"{pfx}.add")
                h = b.relu(out, inplace=True, id=f"{pfx}.relu3")

    with b.block("fc", wrap_unit="fc", inputs=(h,)):
        h = b.adaptive_avg_pool2d(h, output_size=(1, 1), id="avgpool")
        h = b.flatten(h, start_dim=1, end_dim=-1, id="flatten")
        logits = b.linear(h, "fc.weight", "fc.bias", id="fc")

    with b.block("loss", wrap_unit=None, is_loss_block=True, inputs=(logits, y_tgt)):
        b.cross_entropy(logits, y_tgt, upcast_dtype="fp32", release_logits_before_backward=False, id="cross_entropy")

    return b.build()


def build_simple_transformer_graph(config_path: Path, *, batch_size: int, seq_len: int) -> ModelGraphSpec:
    """Build kapilsh/memory_viz style 4L Transformer graph purely from config.json."""
    raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
    d = int(raw["hidden_size"])
    heads = int(raw["num_attention_heads"])
    num_layers = int(raw["num_hidden_layers"])
    ff = int(raw["intermediate_size"])
    hdim = d // heads

    b = ModelGraphBuilder(Path(config_path).stem)
    for i in range(num_layers):
        grp = f"layer.{i}"
        b.add_param(f"layers.{i}.attn.in_proj_weight", grp, (3 * d, d), dtype="fp32", role="attn", tp_axis="col")
        b.add_param(f"layers.{i}.attn.in_proj_bias", grp, (3 * d,), dtype="fp32", role="attn", tp_axis="col")
        b.add_param(f"layers.{i}.attn.out_proj.weight", grp, (d, d), dtype="fp32", role="attn", tp_axis="row")
        b.add_param(f"layers.{i}.attn.out_proj.bias", grp, (d,), dtype="fp32", role="attn")
        b.add_param(f"layers.{i}.ln1.weight", grp, (d,), dtype="fp32", role="norm")
        b.add_param(f"layers.{i}.ln1.bias", grp, (d,), dtype="fp32", role="norm")
        b.add_param(f"layers.{i}.ln2.weight", grp, (d,), dtype="fp32", role="norm")
        b.add_param(f"layers.{i}.ln2.bias", grp, (d,), dtype="fp32", role="norm")
        b.add_param(f"layers.{i}.ff.0.weight", grp, (ff, d), dtype="fp32", role="mlp", tp_axis="col")
        b.add_param(f"layers.{i}.ff.0.bias", grp, (ff,), dtype="fp32", role="mlp", tp_axis="col")
        b.add_param(f"layers.{i}.ff.2.weight", grp, (d, ff), dtype="fp32", role="mlp", tp_axis="row")
        b.add_param(f"layers.{i}.ff.2.bias", grp, (d,), dtype="fp32", role="mlp")

    x = b.add_input("input.hidden", (batch_size, seq_len, d), dtype="fp32", category="input", requires_grad=True)
    for i in range(num_layers):
        grp = f"layer.{i}"
        with b.block(grp, wrap_unit=grp, checkpoint=False, inputs=(x,)):
            n1 = b.layer_norm(x, f"layers.{i}.ln1.weight", f"layers.{i}.ln1.bias", id=f"{grp}.ln1")
            qkv = b.linear(n1, f"layers.{i}.attn.in_proj_weight", f"layers.{i}.attn.in_proj_bias", id=f"{grp}.in_proj")
            q = b.op("slice", id=f"{grp}.q_slice", inputs=(qkv,), attrs={"dim": 2, "start": 0, "end": d})
            k = b.op("slice", id=f"{grp}.k_slice", inputs=(qkv,), attrs={"dim": 2, "start": d, "end": 2 * d})
            v = b.op("slice", id=f"{grp}.v_slice", inputs=(qkv,), attrs={"dim": 2, "start": 2 * d, "end": 3 * d})
            qt = b.transpose(b.view(q, (batch_size, seq_len, heads, hdim), id=f"{grp}.qv"), 1, 2, id=f"{grp}.qt")
            kt = b.transpose(b.view(k, (batch_size, seq_len, heads, hdim), id=f"{grp}.kv"), 1, 2, id=f"{grp}.kt")
            vt = b.transpose(b.view(v, (batch_size, seq_len, heads, hdim), id=f"{grp}.vv"), 1, 2, id=f"{grp}.vt")
            ctx = b.flash_attention(qt, kt, vt, num_heads=heads, id=f"{grp}.attn")
            ct = b.reshape(b.transpose(ctx, 1, 2, id=f"{grp}.ct"), (batch_size, seq_len, d), id=f"{grp}.cv")
            aout = b.linear(ct, f"layers.{i}.attn.out_proj.weight", f"layers.{i}.attn.out_proj.bias", id=f"{grp}.out_proj")
            r1 = b.add(x, aout, id=f"{grp}.res1")
            n2 = b.layer_norm(r1, f"layers.{i}.ln2.weight", f"layers.{i}.ln2.bias", id=f"{grp}.ln2")
            fc1 = b.linear(n2, f"layers.{i}.ff.0.weight", f"layers.{i}.ff.0.bias", id=f"{grp}.ff0")
            act = b.gelu(fc1, id=f"{grp}.gelu")
            fc2 = b.linear(act, f"layers.{i}.ff.2.weight", f"layers.{i}.ff.2.bias", id=f"{grp}.ff2")
            x = b.add(r1, fc2, id=f"{grp}.res2")

    with b.block("loss", wrap_unit=None, is_loss_block=True, inputs=(x,)):
        b.square_mean_loss(x, id="loss")

    return b.build()


def build_hf_causal_lm_graph(
    config_path: Path,
    *,
    seq_len: int,
    batch_size: int = 1,
    checkpoint: bool = False,
    attention_impl: str = "eager",
    experts_impl: str = "eager",
    loss_impl: str = "raw_ce",
    release_logits_before_backward: bool = True,
    fine_grained_moe: bool = False,
    tie_override: Optional[bool] = None,
    cce_tile_tokens: int = 128,
    dtype: str = "bf16",
    cp_size: int = 1,
    tp_attn_div: int = 1,
) -> ModelGraphSpec:
    """Build exact HuggingFace CausalLM ModelGraphSpec strictly from open-source config.json & HF modeling semantics."""
    raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
    tc = raw.get("text_config", raw)
    model_type = str(tc.get("model_type", raw.get("model_type", ""))).lower()

    h = int(tc["hidden_size"])
    v = int(tc["vocab_size"])
    num_layers = int(tc["num_hidden_layers"])
    n_heads = int(tc["num_attention_heads"])
    n_kv = int(tc.get("num_key_value_heads", n_heads))
    head_dim = int(tc.get("head_dim", h // n_heads))
    tie = bool(raw.get("tie_word_embeddings", tc.get("tie_word_embeddings", False))) if tie_override is None else bool(tie_override)

    attn_bias = bool(tc.get("attention_bias", model_type == "qwen2"))
    mlp_bias = bool(tc.get("mlp_bias", False))
    has_qk_norm = bool(tc.get("qk_layernorm", False)) or model_type in (
        "qwen3",
        "qwen3_moe",
        "qwen3_5",
        "qwen3_5_text",
        "qwen3_5_moe",
        "qwen3_5_moe_text",
    )
    attn_output_gate = bool(tc.get("attn_output_gate", False))

    is_mla = bool(tc.get("kv_lora_rank"))
    q_lora_rank = int(tc.get("q_lora_rank") or 0)
    kv_lora_rank = int(tc.get("kv_lora_rank") or 0)
    qk_nope_dim = int(tc.get("qk_nope_head_dim", 128))
    qk_rope_dim = int(tc.get("qk_rope_head_dim", 64))
    v_head_dim_mla = int(tc.get("v_head_dim", 128))

    num_experts = int(tc.get("num_experts", tc.get("n_routed_experts", tc.get("num_local_experts", 0))))
    top_k = int(tc.get("num_experts_per_tok", 0))
    moe_inter = int(tc.get("moe_intermediate_size") or tc.get("intermediate_size", 0))
    n_shared = int(tc.get("n_shared_experts", 0))
    shared_inter = int(tc.get("shared_expert_intermediate_size", n_shared * moe_inter))
    dense_inter = int(tc.get("intermediate_size", moe_inter or (4 * h)))
    first_k_dense = int(tc.get("first_k_dense_replace", 0))

    raw_types = tc.get("layer_types")
    if isinstance(raw_types, list) and len(raw_types) >= num_layers:
        layer_types = ["linear" if "linear" in str(t) else "full" for t in raw_types[:num_layers]]
    elif is_mla:
        layer_types = ["mla"] * num_layers
    else:
        layer_types = ["full"] * num_layers

    # In HF transformers, all RMSNorm modules (Llama/Mistral/Qwen/DeepSeek/GLM) compute in float32
    norm_upcast = "fp32"
    s_local = max(1, seq_len // max(1, cp_size))
    tokens = batch_size * s_local

    b = ModelGraphBuilder(Path(config_path).stem)
    b.add_source_file(f"transformers/models/{model_type or 'auto'}/modeling_{model_type or 'auto'}.py")

    b.add_param("model.embed_tokens.weight", "embedding", (v, h), dtype=dtype, role="embed", tp_axis="col")
    rope_factor = float(tc.get("rope_parameters", {}).get("partial_rotary_factor", 1.0)) if isinstance(tc.get("rope_parameters"), dict) else 1.0
    rope_dim = int(head_dim * rope_factor)
    b.add_buffer("model.rotary_emb.inv_freq", "embedding", (max(1, rope_dim // 2),), dtype="fp32", persistent=True)

    q_out = n_heads * head_dim * (2 if attn_output_gate else 1)
    kv_out = n_kv * head_dim
    o_in = n_heads * head_dim
    n_heads_local = max(1, n_heads // max(1, tp_attn_div))
    n_kv_local = max(1, n_kv // max(1, tp_attn_div))
    o_in_local = n_heads_local * head_dim

    for i, ltype in enumerate(layer_types):
        layer_has_moe = num_experts > 0 and i >= first_k_dense
        nonexp_grp = f"layer.{i}.non_expert" if (fine_grained_moe and layer_has_moe) else f"layer.{i}"
        exp_grp = f"layer.{i}.experts" if (fine_grained_moe and layer_has_moe) else f"layer.{i}"

        b.add_param(f"model.layers.{i}.input_layernorm.weight", nonexp_grp, (h,), dtype=dtype, role="norm")
        b.add_param(f"model.layers.{i}.post_attention_layernorm.weight", nonexp_grp, (h,), dtype=dtype, role="norm")

        if ltype == "mla":
            qk_hdim = qk_nope_dim + qk_rope_dim
            if q_lora_rank > 0:
                b.add_param(f"model.layers.{i}.self_attn.q_a_proj.weight", nonexp_grp, (q_lora_rank, h), dtype=dtype, role="attn")
                b.add_param(f"model.layers.{i}.self_attn.q_a_layernorm.weight", nonexp_grp, (q_lora_rank,), dtype=dtype, role="norm")
                b.add_param(f"model.layers.{i}.self_attn.q_b_proj.weight", nonexp_grp, (n_heads * qk_hdim, q_lora_rank), dtype=dtype, role="attn", tp_axis="col")
            else:
                b.add_param(f"model.layers.{i}.self_attn.q_proj.weight", nonexp_grp, (n_heads * qk_hdim, h), dtype=dtype, role="attn", tp_axis="col")
            b.add_param(f"model.layers.{i}.self_attn.kv_a_proj_with_mqa.weight", nonexp_grp, (kv_lora_rank + qk_rope_dim, h), dtype=dtype, role="attn")
            b.add_param(f"model.layers.{i}.self_attn.kv_a_layernorm.weight", nonexp_grp, (kv_lora_rank,), dtype=dtype, role="norm")
            b.add_param(f"model.layers.{i}.self_attn.kv_b_proj.weight", nonexp_grp, (n_heads * (qk_nope_dim + v_head_dim_mla), kv_lora_rank), dtype=dtype, role="attn", tp_axis="col")
            b.add_param(f"model.layers.{i}.self_attn.o_proj.weight", nonexp_grp, (h, n_heads * v_head_dim_mla), dtype=dtype, role="attn", tp_axis="row")
        elif ltype == "linear":
            lk_h = int(tc["linear_num_key_heads"])
            lk_d = int(tc["linear_key_head_dim"])
            lv_h = int(tc["linear_num_value_heads"])
            lv_d = int(tc["linear_value_head_dim"])
            lck = int(tc.get("linear_conv_kernel_dim", 4))
            lk_dim = lk_h * lk_d
            lv_dim = lv_h * lv_d
            qkv_dim = 2 * lk_dim + lv_dim
            b.add_param(f"model.layers.{i}.linear_attn.in_proj_qkv.weight", nonexp_grp, (qkv_dim, h), dtype=dtype, role="attn", tp_axis="col")
            b.add_param(f"model.layers.{i}.linear_attn.in_proj_z.weight", nonexp_grp, (lv_dim, h), dtype=dtype, role="attn", tp_axis="col")
            b.add_param(f"model.layers.{i}.linear_attn.out_proj.weight", nonexp_grp, (h, lv_dim), dtype=dtype, role="attn", tp_axis="row")
            b.add_param(f"model.layers.{i}.linear_attn.in_proj_b.weight", nonexp_grp, (lv_h, h), dtype=dtype, role="attn")
            b.add_param(f"model.layers.{i}.linear_attn.in_proj_a.weight", nonexp_grp, (lv_h, h), dtype=dtype, role="attn")
            b.add_param(f"model.layers.{i}.linear_attn.conv1d.weight", nonexp_grp, (qkv_dim, 1, lck), dtype=dtype, role="attn")
            b.add_param(f"model.layers.{i}.linear_attn.norm.weight", nonexp_grp, (lv_d,), dtype=dtype, role="norm")
            b.add_param(f"model.layers.{i}.linear_attn.dt_bias", nonexp_grp, (lv_h,), dtype=dtype, role="attn")
            b.add_param(f"model.layers.{i}.linear_attn.A_log", nonexp_grp, (lv_h,), dtype=dtype, role="attn")
        else:
            b.add_param(f"model.layers.{i}.self_attn.q_proj.weight", nonexp_grp, (q_out, h), dtype=dtype, role="attn", tp_axis="col")
            b.add_param(f"model.layers.{i}.self_attn.k_proj.weight", nonexp_grp, (kv_out, h), dtype=dtype, role="attn", tp_axis="col")
            b.add_param(f"model.layers.{i}.self_attn.v_proj.weight", nonexp_grp, (kv_out, h), dtype=dtype, role="attn", tp_axis="col")
            b.add_param(f"model.layers.{i}.self_attn.o_proj.weight", nonexp_grp, (h, o_in), dtype=dtype, role="attn", tp_axis="row")
            if attn_bias:
                b.add_param(f"model.layers.{i}.self_attn.q_proj.bias", nonexp_grp, (q_out,), dtype=dtype, role="attn", tp_axis="col")
                b.add_param(f"model.layers.{i}.self_attn.k_proj.bias", nonexp_grp, (kv_out,), dtype=dtype, role="attn", tp_axis="col")
                b.add_param(f"model.layers.{i}.self_attn.v_proj.bias", nonexp_grp, (kv_out,), dtype=dtype, role="attn", tp_axis="col")
            if has_qk_norm:
                b.add_param(f"model.layers.{i}.self_attn.q_norm.weight", nonexp_grp, (head_dim,), dtype=dtype, role="norm")
                b.add_param(f"model.layers.{i}.self_attn.k_norm.weight", nonexp_grp, (head_dim,), dtype=dtype, role="norm")

        if layer_has_moe:
            b.add_param(f"model.layers.{i}.mlp.gate.weight", nonexp_grp, (num_experts, h), dtype=dtype, role="mlp")
            b.add_param(f"model.layers.{i}.mlp.experts.gate_up_proj", exp_grp, (num_experts, 2 * moe_inter, h), dtype=dtype, role="expert", tp_axis="col", is_expert=True)
            b.add_param(f"model.layers.{i}.mlp.experts.down_proj", exp_grp, (num_experts, h, moe_inter), dtype=dtype, role="expert", tp_axis="row", is_expert=True)
            if shared_inter > 0:
                b.add_param(f"model.layers.{i}.mlp.shared_expert.gate_proj.weight", nonexp_grp, (shared_inter, h), dtype=dtype, role="mlp", tp_axis="col")
                b.add_param(f"model.layers.{i}.mlp.shared_expert.up_proj.weight", nonexp_grp, (shared_inter, h), dtype=dtype, role="mlp", tp_axis="col")
                b.add_param(f"model.layers.{i}.mlp.shared_expert.down_proj.weight", nonexp_grp, (h, shared_inter), dtype=dtype, role="mlp", tp_axis="row")
                b.add_param(f"model.layers.{i}.mlp.shared_expert_gate.weight", nonexp_grp, (1, h), dtype=dtype, role="mlp")
        else:
            b.add_param(f"model.layers.{i}.mlp.gate_proj.weight", nonexp_grp, (dense_inter, h), dtype=dtype, role="mlp", tp_axis="col")
            b.add_param(f"model.layers.{i}.mlp.up_proj.weight", nonexp_grp, (dense_inter, h), dtype=dtype, role="mlp", tp_axis="col")
            b.add_param(f"model.layers.{i}.mlp.down_proj.weight", nonexp_grp, (h, dense_inter), dtype=dtype, role="mlp", tp_axis="row")
            if mlp_bias:
                b.add_param(f"model.layers.{i}.mlp.gate_proj.bias", nonexp_grp, (dense_inter,), dtype=dtype, role="mlp", tp_axis="col")
                b.add_param(f"model.layers.{i}.mlp.up_proj.bias", nonexp_grp, (dense_inter,), dtype=dtype, role="mlp", tp_axis="col")
                b.add_param(f"model.layers.{i}.mlp.down_proj.bias", nonexp_grp, (h,), dtype=dtype, role="mlp")

    b.add_param("model.norm.weight", "norm", (h,), dtype=dtype, role="norm")
    head_grp = "embedding" if tie else "lm_head"
    b.add_param(
        "lm_head.weight",
        head_grp,
        (v, h),
        dtype=dtype,
        role="head",
        tied_to="model.embed_tokens.weight" if tie else None,
        tp_axis="col",
    )

    input_ids = b.add_input("input_ids", (batch_size, s_local), dtype="int64", category="input", requires_grad=False)
    labels = b.add_input("labels", (batch_size, s_local), dtype="int64", category="input", requires_grad=False)

    with b.block("embedding", wrap_unit="embedding", checkpoint=False, inputs=(input_ids,)):
        x = b.embedding(input_ids, "model.embed_tokens.weight", id="embedding.forward")

    for i, ltype in enumerate(layer_types):
        layer_has_moe = num_experts > 0 and i >= first_k_dense
        blk_wrap = None if (fine_grained_moe and layer_has_moe) else f"layer.{i}"
        with b.block(f"layer.{i}", wrap_unit=blk_wrap, checkpoint=checkpoint, inputs=(x,)):
            n1 = b.rmsnorm(x, f"model.layers.{i}.input_layernorm.weight", upcast_dtype=norm_upcast, id=f"layer.{i}.input_layernorm")

            if ltype == "mla":
                if q_lora_rank > 0:
                    qa = b.linear(n1, f"model.layers.{i}.self_attn.q_a_proj.weight", id=f"layer.{i}.mla.qa")
                    qan = b.rmsnorm(qa, f"model.layers.{i}.self_attn.q_a_layernorm.weight", upcast_dtype=norm_upcast, id=f"layer.{i}.mla.qa_norm")
                    q_proj = b.linear(qan, f"model.layers.{i}.self_attn.q_b_proj.weight", id=f"layer.{i}.mla.qb")
                else:
                    q_proj = b.linear(n1, f"model.layers.{i}.self_attn.q_proj.weight", id=f"layer.{i}.mla.q")
                kva = b.linear(n1, f"model.layers.{i}.self_attn.kv_a_proj_with_mqa.weight", id=f"layer.{i}.mla.kva")
                kvl = b.op("slice", id=f"layer.{i}.mla.kvl", inputs=(kva,), attrs={"dim": 2, "start": 0, "end": kv_lora_rank})
                kvan = b.rmsnorm(kvl, f"model.layers.{i}.self_attn.kv_a_layernorm.weight", upcast_dtype=norm_upcast, id=f"layer.{i}.mla.kva_norm")
                kvb = b.linear(kvan, f"model.layers.{i}.self_attn.kv_b_proj.weight", id=f"layer.{i}.mla.kvb")
                k_nope = b.op("slice", id=f"layer.{i}.mla.k_slice", inputs=(kvb,), attrs={"dim": 2, "start": 0, "end": n_heads * qk_nope_dim})
                v_proj = b.op("slice", id=f"layer.{i}.mla.v_slice", inputs=(kvb,), attrs={"dim": 2, "start": n_heads * qk_nope_dim, "end": n_heads * (qk_nope_dim + v_head_dim_mla)})
                qt = b.transpose(b.view(q_proj, (batch_size, s_local, n_heads, qk_nope_dim + qk_rope_dim), id=f"layer.{i}.mla.qv"), 1, 2, id=f"layer.{i}.mla.qt")
                kt = b.transpose(b.view(k_nope, (batch_size, s_local, n_heads, qk_nope_dim), id=f"layer.{i}.mla.kv"), 1, 2, id=f"layer.{i}.mla.kt")
                vt = b.transpose(b.view(v_proj, (batch_size, s_local, n_heads, v_head_dim_mla), id=f"layer.{i}.mla.vv"), 1, 2, id=f"layer.{i}.mla.vt")
                k_q = b.op("slice", id=f"layer.{i}.mla.q_nope", inputs=(qt,), attrs={"dim": 3, "start": 0, "end": qk_nope_dim})
                if attention_impl == "eager":
                    scores = b.matmul(k_q, kt, transpose_b=True, id=f"layer.{i}.mla.scores")
                    probs_fp32 = b.softmax(scores, upcast_dtype="fp32", id=f"layer.{i}.mla")
                    probs = b.cast(probs_fp32, "compute", id=f"layer.{i}.mla.cast")
                    ctx = b.matmul(probs, vt, id=f"layer.{i}.mla.value")
                else:
                    ctx = b.flash_attention(k_q, kt, vt, num_heads=n_heads, id=f"layer.{i}.mla.flash")
                cv = b.reshape(b.transpose(ctx, 1, 2, id=f"layer.{i}.mla.ct"), (batch_size, s_local, n_heads * v_head_dim_mla), id=f"layer.{i}.mla.cv")
                attn_out = b.linear(cv, f"model.layers.{i}.self_attn.o_proj.weight", id=f"layer.{i}.mla.o_proj")
            elif ltype == "linear":
                lk_h = int(tc["linear_num_key_heads"])
                lk_d = int(tc["linear_key_head_dim"])
                lv_h = int(tc["linear_num_value_heads"])
                lv_d = int(tc["linear_value_head_dim"])
                lv_dim = lv_h * lv_d
                qkv_in = b.linear(n1, f"model.layers.{i}.linear_attn.in_proj_qkv.weight", id=f"layer.{i}.lin.qkv")
                z_in = b.linear(n1, f"model.layers.{i}.linear_attn.in_proj_z.weight", id=f"layer.{i}.lin.z")
                qkv_t = b.transpose(qkv_in, 1, 2, id=f"layer.{i}.lin.qkv_t")
                qkv_dim = 2 * lk_h * lk_d + lv_dim
                conv_out = b.conv1d(qkv_t, f"model.layers.{i}.linear_attn.conv1d.weight", padding=int(tc.get("linear_conv_kernel_dim", 4)) - 1, groups=qkv_dim, slice_len=s_local, id=f"layer.{i}.lin.conv1d")
                num_chunks = max(1, (s_local + 63) // 64)
                gdn_out = b.custom_op(
                    inputs=(conv_out, z_in),
                    params=(f"model.layers.{i}.linear_attn.dt_bias", f"model.layers.{i}.linear_attn.A_log"),
                    outputs_spec=[
                        {"name": f"layer.{i}.gdn.ssm_states", "shape": [batch_size, lv_h, num_chunks, lk_d, lv_d], "dtype": "fp32"},
                        {"name": f"layer.{i}.gdn.intra_chunk", "shape": [batch_size, lv_h, num_chunks, 64, 64], "dtype": "fp32"},
                        {"name": f"layer.{i}.gdn.out", "shape": [batch_size, s_local, lv_dim], "dtype": "compute"},
                    ],
                    save_inputs=(conv_out, z_in),
                    save_outputs=(f"layer.{i}.gdn.ssm_states", f"layer.{i}.gdn.intra_chunk"),
                    backward_temps=[
                        {"name": f"layer.{i}.gdn.dS", "shape": [batch_size, lv_h, num_chunks, lk_d, lv_d], "dtype": "fp32"},
                    ],
                    id=f"layer.{i}.lin.chunk_gated_delta_rule",
                )
                gdn_ctx = gdn_out[-1]
                attn_out = b.linear(gdn_ctx, f"model.layers.{i}.linear_attn.out_proj.weight", id=f"layer.{i}.lin.o_proj")
            else:
                qb = f"model.layers.{i}.self_attn.q_proj.bias" if attn_bias else None
                kb = f"model.layers.{i}.self_attn.k_proj.bias" if attn_bias else None
                vb = f"model.layers.{i}.self_attn.v_proj.bias" if attn_bias else None
                q_proj = b.linear(n1, f"model.layers.{i}.self_attn.q_proj.weight", qb, id=f"layer.{i}.self_attn.q_proj")
                k_proj = b.linear(n1, f"model.layers.{i}.self_attn.k_proj.weight", kb, id=f"layer.{i}.self_attn.k_proj")
                v_proj = b.linear(n1, f"model.layers.{i}.self_attn.v_proj.weight", vb, id=f"layer.{i}.self_attn.v_proj")
                if attn_output_gate:
                    q_proj = b.op("slice", id=f"layer.{i}.self_attn.q_gate_split", inputs=(q_proj,), attrs={"dim": 2, "start": 0, "end": o_in_local})
                qv = b.view(q_proj, (batch_size, s_local, n_heads_local, head_dim), id=f"layer.{i}.self_attn.qv")
                kv = b.view(k_proj, (batch_size, s_local, n_kv_local, head_dim), id=f"layer.{i}.self_attn.kv")
                vv = b.view(v_proj, (batch_size, s_local, n_kv_local, head_dim), id=f"layer.{i}.self_attn.vv")
                if has_qk_norm:
                    qv = b.rmsnorm(qv, f"model.layers.{i}.self_attn.q_norm.weight", upcast_dtype=norm_upcast, id=f"layer.{i}.self_attn.q_norm")
                    kv = b.rmsnorm(kv, f"model.layers.{i}.self_attn.k_norm.weight", upcast_dtype=norm_upcast, id=f"layer.{i}.self_attn.k_norm")
                qt = b.transpose(qv, 1, 2, id=f"layer.{i}.self_attn.qt")
                kt = b.transpose(kv, 1, 2, id=f"layer.{i}.self_attn.kt")
                vt = b.transpose(vv, 1, 2, id=f"layer.{i}.self_attn.vt")
                if attention_impl == "eager":
                    kr = b.repeat_kv(kt, n_heads_local, n_kv_local, id=f"layer.{i}.self_attn.repeat_k")
                    vr = b.repeat_kv(vt, n_heads_local, n_kv_local, id=f"layer.{i}.self_attn.repeat_v")
                    scores = b.matmul(qt, kr, transpose_b=True, id=f"layer.{i}.self_attn.scores")
                    probs_fp32 = b.softmax(scores, upcast_dtype="fp32", id=f"layer.{i}.attention")
                    probs = b.cast(probs_fp32, "compute", id=f"layer.{i}.self_attn.cast")
                    ctx = b.matmul(probs, vr, id=f"layer.{i}.self_attn.value")
                else:
                    ctx = b.flash_attention(qt, kt, vt, num_heads=n_heads_local, id=f"layer.{i}.self_attn.flash")
                cv = b.reshape(b.transpose(ctx, 1, 2, id=f"layer.{i}.self_attn.ct"), (batch_size, s_local, o_in_local), id=f"layer.{i}.self_attn.cv")
                attn_out = b.linear(cv, f"model.layers.{i}.self_attn.o_proj.weight", id=f"layer.{i}.self_attn.o_proj")

            r1 = b.add(x, attn_out, id=f"layer.{i}.res1")
            n2 = b.rmsnorm(r1, f"model.layers.{i}.post_attention_layernorm.weight", upcast_dtype=norm_upcast, id=f"layer.{i}.post_attention_layernorm")

            if layer_has_moe:
                _ = b.linear(n2, f"model.layers.{i}.mlp.gate.weight", id=f"layer.{i}.moe.router")
                tok2d = b.view(n2, (tokens, h), id=f"layer.{i}.moe.tok2d")
                disp = b.ep_all_to_all(tok2d, direction="dispatch", id=f"layer.{i}.ep.dispatch")
                egu = b.grouped_matmul(
                    disp,
                    f"model.layers.{i}.mlp.experts.gate_up_proj",
                    top_k=top_k,
                    out_dim=2 * moe_inter,
                    transpose_weight_in_backward=(experts_impl == "grouped_matmul"),
                    id=f"layer.{i}.moe.gate_up",
                )
                eact = b.silu(egu, id=f"layer.{i}.moe.silu")
                edown = b.grouped_matmul(
                    eact,
                    f"model.layers.{i}.mlp.experts.down_proj",
                    top_k=top_k,
                    out_dim=h,
                    transpose_weight_in_backward=False,
                    id=f"layer.{i}.moe.down",
                )
                # grouped_matmul outputs (tokens*top_k, h); mark already_routed on down
                b._cur_block.ops[-1].attrs["already_routed"] = True  # type: ignore[union-attr]
                ecomb = b.ep_all_to_all(edown, direction="combine", id=f"layer.{i}.ep.combine")
                ev = b.view(ecomb, (batch_size, top_k * s_local, h), id=f"layer.{i}.moe.ev")
                mout = b.op("slice", id=f"layer.{i}.moe.reduce", inputs=(ev,), attrs={"dim": 1, "start": 0, "end": s_local})
                if shared_inter > 0:
                    sg = b.linear(n2, f"model.layers.{i}.mlp.shared_expert.gate_proj.weight", id=f"layer.{i}.sh.gate")
                    su = b.linear(n2, f"model.layers.{i}.mlp.shared_expert.up_proj.weight", id=f"layer.{i}.sh.up")
                    sa = b.silu_mul(sg, su, id=f"layer.{i}.sh.silu_mul")
                    sd = b.linear(sa, f"model.layers.{i}.mlp.shared_expert.down_proj.weight", id=f"layer.{i}.sh.down")
                    mout = b.add(mout, sd, id=f"layer.{i}.moe.shared_sum")
            else:
                gb = f"model.layers.{i}.mlp.gate_proj.bias" if mlp_bias else None
                ub = f"model.layers.{i}.mlp.up_proj.bias" if mlp_bias else None
                db = f"model.layers.{i}.mlp.down_proj.bias" if mlp_bias else None
                g_out = b.linear(n2, f"model.layers.{i}.mlp.gate_proj.weight", gb, id=f"layer.{i}.mlp.gate_proj")
                u_out = b.linear(n2, f"model.layers.{i}.mlp.up_proj.weight", ub, id=f"layer.{i}.mlp.up_proj")
                act = b.silu_mul(g_out, u_out, id=f"layer.{i}.mlp.silu_mul")
                mout = b.linear(act, f"model.layers.{i}.mlp.down_proj.weight", db, id=f"layer.{i}.mlp.down_proj")

            x = b.add(r1, mout, id=f"layer.{i}.res2")

    with b.block("norm", wrap_unit="norm", checkpoint=False, inputs=(x,)):
        hidden = b.rmsnorm(x, "model.norm.weight", upcast_dtype=norm_upcast, id="final_norm")

    if loss_impl == "chunked_cce":
        with b.block("loss", wrap_unit=head_grp, checkpoint=False, is_loss_block=True, inputs=(hidden, labels)):
            b.chunked_cross_entropy(hidden, labels, "lm_head.weight", tile_tokens=cce_tile_tokens, dual_dw_buffer=False, id="loss")
    else:
        with b.block("lm_head", wrap_unit=head_grp, checkpoint=False, inputs=(hidden,)):
            logits = b.linear(hidden, "lm_head.weight", id="lm_head")
        with b.block("loss", wrap_unit=None, checkpoint=False, is_loss_block=True, inputs=(logits, labels)):
            b.cross_entropy(logits, labels, upcast_dtype="fp32", release_logits_before_backward=release_logits_before_backward, id="loss")

    return b.build()
