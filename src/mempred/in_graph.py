"""In-graph forward & reverse-mode AD computation builders."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from .config import TrainingPlan
from .graph import MemoryGraph
from .schema import LayerSpec, ModelSpec, dtype_width


class TransformerInGraphBuilder:
    """Builds exact forward + reverse-mode AD computation events for Transformer/Hybrid-MoE models."""

    def __init__(self, graph: MemoryGraph, model: ModelSpec, plan: TrainingPlan) -> None:
        self.g = graph
        self.m = model
        self.p = plan
        self.c_bytes = dtype_width(plan.compute_dtype)

    def _tokens(self, seq_len: int) -> int:
        return max(1, (self.p.micro_batch_size * seq_len) // max(1, self.p.cp_size))

    def _hidden_bytes(self, tokens: int) -> int:
        return tokens * self.m.hidden_size * self.c_bytes

    def _boundary_bytes(self, tokens: int) -> int:
        return tokens * self.m.hidden_size * self.m.hc_count * self.c_bytes

    def _emit_rmsnorm(
        self,
        prefix: str,
        module: str,
        x_id: Optional[int],
        weight_ids: List[int],
        tokens: int,
        width: int,
        fp32_upcast: bool,
        save_out: bool = True,
    ) -> Tuple[Optional[int], List[int]]:
        """Model Qwen/Transformer RMSNorm saved tensors (x.float(), norm(x.float()), optional out)."""
        saved: List[int] = []
        if fp32_upcast:
            xf32 = self.g.temp(
                f"{prefix}.to_fp32",
                tokens * width * 4,
                module=module,
                inputs=[x_id, *weight_ids],
                category="activation",
                shape=(tokens, width),
                dtype="fp32",
            )
            nf32 = self.g.temp(
                f"{prefix}.norm_fp32",
                tokens * width * 4,
                module=module,
                inputs=[xf32],
                category="activation",
                shape=(tokens, width),
                dtype="fp32",
            )
            saved.extend([xf32, nf32])
            if save_out:
                out = self.g.temp(
                    f"{prefix}.out",
                    tokens * width * self.c_bytes,
                    module=module,
                    inputs=[nf32, *weight_ids],
                    category="activation",
                    shape=(tokens, width),
                    dtype=self.p.compute_dtype,
                )
                saved.append(out)
                return out, [s for s in saved if s is not None]
            return nf32, [s for s in saved if s is not None]

        # Standard LayerNorm / RMSNorm (e.g. simple_transformer saves out, mean, rstd)
        out = self.g.temp(
            f"{prefix}.out",
            tokens * width * self.c_bytes,
            module=module,
            inputs=[x_id, *weight_ids],
            category="activation",
            shape=(tokens, width),
            dtype=self.p.compute_dtype,
        )
        mean = self.g.temp(
            f"{prefix}.mean",
            tokens * 4,
            module=module,
            inputs=[x_id],
            category="activation",
            shape=(tokens,),
            dtype="fp32",
        )
        rstd = self.g.temp(
            f"{prefix}.rstd",
            tokens * 4,
            module=module,
            inputs=[x_id],
            category="activation",
            shape=(tokens,),
            dtype="fp32",
        )
        saved.extend([x for x in (out, mean, rstd) if x is not None])
        return out, saved

    def forward_inputs(self, seq_len: int) -> Tuple[int, int]:
        tokens = self._tokens(seq_len)
        b_tok, b_lbl = self.g.emit(
            "batch.inputs",
            module="data",
            outputs=[
                ("input_ids", "input", tokens * 8, (self.p.micro_batch_size, seq_len), "int64"),
                ("labels", "input", tokens * 8, (self.p.micro_batch_size, seq_len), "int64"),
            ],
            external=True,
        )
        return b_tok, b_lbl

    def forward_vision_aux(self, weight_ids: List[int]) -> List[int]:
        """Emit vision encoder checkpoint boundaries when multimodal tower is active."""
        if not self.m.has_vision or self.p.inference_only:
            return []
        # Representative multimodal patch sequence (~256 tokens per microbatch)
        vis_tokens = 256 * self.p.micro_batch_size
        per_block = vis_tokens * self.m.vision_hidden * self.c_bytes
        saved: List[int] = []
        for idx in range(max(1, self.m.vision_layers)):
            bid = self.g.temp(
                f"vision.block.{idx}.ckpt",
                per_block,
                module="vision",
                inputs=weight_ids,
                category="checkpoint",
                shape=(vis_tokens, self.m.vision_hidden),
                dtype=self.p.compute_dtype,
                pinned=True,
            )
            if bid is not None:
                saved.append(bid)
        return saved

    def forward_embedding(self, tok_id: int, weight_ids: List[int], seq_len: int) -> int:
        tokens = self._tokens(seq_len)
        b = self._boundary_bytes(tokens)
        out = self.g.temp(
            "embedding.forward",
            b,
            module="embedding",
            inputs=[tok_id, *weight_ids],
            category="activation",
            shape=(tokens, self.m.hidden_size * self.m.hc_count),
            dtype=self.p.compute_dtype,
        )
        assert out is not None
        return out

    def forward_layer(
        self,
        layer: LayerSpec,
        x_id: Optional[int],
        weight_ids: List[int],
        seq_len: int,
        *,
        recompute: bool = False,
        ep_runtime=None,
    ) -> Tuple[Optional[int], Dict[str, List[int]]]:
        """Execute one Transformer/Hybrid-MoE layer forward (or recompute inside backward)."""
        tokens = self._tokens(seq_len)
        b = self.p.micro_batch_size
        s_local = max(1, seq_len // max(1, self.p.cp_size))
        h = self.m.hidden_size
        hc = layer.hc_count
        mod = f"layer.{layer.index}"
        pfx = f"{mod}.recompute" if recompute else mod

        in_width = h * hc
        norm1_out, norm1_saved = self._emit_rmsnorm(
            f"{pfx}.input_layernorm", mod, x_id, weight_ids, tokens, in_width, layer.norm_fp32_upcast, save_out=True
        )

        attn_saved: List[int] = list(norm1_saved)
        if x_id is not None:
            attn_saved.append(x_id)
        probs_fp32_id: Optional[int] = None
        probs_comp_id: Optional[int] = None

        if layer.attention_type == "linear":
            qkv_dim = 2 * layer.linear_k_dim + layer.linear_v_dim
            qkv = self.g.temp(f"{pfx}.linear_attn.in_proj_qkv", tokens * qkv_dim * self.c_bytes, module=mod, inputs=[norm1_out, *weight_ids])
            z = self.g.temp(f"{pfx}.linear_attn.in_proj_z", tokens * layer.linear_v_dim * self.c_bytes, module=mod, inputs=[norm1_out, *weight_ids])
            conv = self.g.temp(f"{pfx}.linear_attn.conv1d", tokens * qkv_dim * self.c_bytes, module=mod, inputs=[qkv, *weight_ids])
            # torch_chunk_gated_delta_rule: 3 padded FP32 (q,k,v) tensors + chunk SSM state & intra-chunk scores
            pad_qkv = self.g.emit(
                f"{pfx}.linear_attn.gdn_pad",
                module=mod,
                inputs=[conv],
                outputs=[
                    (f"{pfx}.gdn.pad_{name}", "activation", tokens * layer.linear_v_dim * 4, (tokens, layer.linear_v_dim), "fp32")
                    for name in ("q", "k", "v")
                ],
            )
            # Chunked SSM recurrence state: chunk_size=64 -> NT = ceil(s_local / 64), [B, H_v, NT, d_k, d_v] + intra-chunk + norm_gated
            num_chunks = max(1, (s_local + 63) // 64)
            v_heads = max(1, layer.linear_v_dim // 128)
            ssm_state_bytes = b * v_heads * num_chunks * 128 * 128 * 4
            intra_chunk_bytes = 4 * b * v_heads * num_chunks * 64 * 64 * 4
            gdn_ctx_bytes = tokens * layer.linear_v_dim * self.c_bytes
            # Eager PyTorch chunk_gated_delta_rule saved FP32 intermediates + sequence-level causal/decay masks
            gdn_misc_bytes = tokens * (10 * layer.linear_v_dim + 2 * layer.linear_k_dim) * 4 + 2 * b * s_local * s_local * 4
            gdn_nodes = self.g.emit(
                f"{pfx}.linear_attn.chunk_gated_delta_rule",
                module=mod,
                inputs=[*pad_qkv, z, *weight_ids],
                outputs=[
                    (f"{pfx}.gdn.ssm_states", "activation", ssm_state_bytes, (b, v_heads, num_chunks, 128, 128), "fp32"),
                    (f"{pfx}.gdn.intra_chunk", "activation", intra_chunk_bytes, (b, v_heads, num_chunks, 64, 64), "fp32"),
                    (f"{pfx}.gdn.misc", "activation", gdn_misc_bytes, (tokens,), "fp32"),
                    (f"{pfx}.gdn.out", "activation", gdn_ctx_bytes, (tokens, layer.linear_v_dim), self.p.compute_dtype),
                ],
            )
            attn_out = self.g.temp(f"{pfx}.linear_attn.out_proj", tokens * h * self.c_bytes, module=mod, inputs=[gdn_nodes[-1], *weight_ids])
            attn_saved.extend([x for x in [qkv, z, conv, *pad_qkv, *gdn_nodes, attn_out] if x is not None])
        elif layer.attention_type == "mla":
            q_latent = None
            if layer.q_lora_rank > 0:
                q_latent = self.g.temp(f"{pfx}.mla.q_a_proj", tokens * layer.q_lora_rank * self.c_bytes, module=mod, inputs=[norm1_out, *weight_ids])
            q_up = self.g.temp(f"{pfx}.mla.q_b_proj", tokens * layer.q_dim * self.c_bytes, module=mod, inputs=[q_latent or norm1_out, *weight_ids])
            kv_latent = self.g.temp(f"{pfx}.mla.kv_a_proj", tokens * layer.kv_dim * self.c_bytes, module=mod, inputs=[norm1_out, *weight_ids])
            kv_up = self.g.temp(f"{pfx}.mla.kv_b_proj", tokens * (layer.q_dim + layer.v_dim) * self.c_bytes, module=mod, inputs=[kv_latent, *weight_ids])
            n_heads = layer.num_attention_heads if layer.num_attention_heads > 0 else max(1, layer.v_dim // 128)
            probs_fp32_id: Optional[int] = None
            probs_comp_id: Optional[int] = None
            if self.p.attention_impl == "eager":
                att_shape = (b, n_heads, s_local, s_local)
                att_elem = b * n_heads * s_local * s_local
                scores = self.g.temp(f"{pfx}.mla.scores", att_elem * self.c_bytes, module=mod, inputs=[q_up, kv_up], shape=att_shape, dtype=self.p.compute_dtype)
                probs_fp32_id = self.g.temp(f"{pfx}.mla.softmax", att_elem * 4, module=mod, inputs=[scores], shape=att_shape, dtype="fp32")
                if self.c_bytes != 4:
                    probs_comp_id = self.g.temp(f"{pfx}.mla.cast", att_elem * self.c_bytes, module=mod, inputs=[probs_fp32_id], shape=att_shape, dtype=self.p.compute_dtype)
                else:
                    probs_comp_id = probs_fp32_id
                ctx = self.g.temp(f"{pfx}.mla.value", tokens * layer.v_dim * self.c_bytes, module=mod, inputs=[probs_comp_id, kv_up], shape=(tokens, layer.v_dim), dtype=self.p.compute_dtype)
                attn_core_saved = [x for x in (probs_fp32_id, probs_comp_id if probs_comp_id != probs_fp32_id else None, ctx) if x is not None]
                attn_core_out = ctx
            else:
                attn_core = self.g.emit(
                    f"{pfx}.mla.flash",
                    module=mod,
                    inputs=[q_up, kv_up],
                    outputs=[
                        (f"{pfx}.mla.softmax_lse", "activation", tokens * n_heads * 4, (tokens, n_heads), "fp32"),
                        (f"{pfx}.mla.ctx", "activation", tokens * layer.v_dim * self.c_bytes, (tokens, layer.v_dim), self.p.compute_dtype),
                    ],
                )
                attn_core_saved = list(attn_core)
                attn_core_out = attn_core[-1]
            attn_out = self.g.temp(f"{pfx}.mla.o_proj", tokens * h * self.c_bytes, module=mod, inputs=[attn_core_out, *weight_ids])
            attn_saved.extend([x for x in [q_latent, q_up, kv_latent, kv_up, *attn_core_saved, attn_out] if x is not None])
        else:
            q_out = layer.q_dim * (2 if layer.attn_output_gate else 1)
            q_proj = self.g.temp(f"{pfx}.self_attn.q_proj", tokens * q_out * self.c_bytes, module=mod, inputs=[norm1_out, *weight_ids])
            k_proj = self.g.temp(f"{pfx}.self_attn.k_proj", tokens * layer.kv_dim * self.c_bytes, module=mod, inputs=[norm1_out, *weight_ids])
            v_proj = self.g.temp(f"{pfx}.self_attn.v_proj", tokens * layer.kv_dim * self.c_bytes, module=mod, inputs=[norm1_out, *weight_ids])
            n_heads = layer.num_attention_heads if layer.num_attention_heads > 0 else max(1, layer.q_dim // 128)
            n_kv = layer.num_key_value_heads if layer.num_key_value_heads > 0 else n_heads
            probs_fp32_id = None
            probs_comp_id = None
            kv_rep_saved: List[Optional[int]] = [k_proj, v_proj]
            if self.p.attention_impl == "eager":
                k_in, v_in = k_proj, v_proj
                if n_heads != n_kv:
                    k_rep, v_rep = self.g.emit(
                        f"{pfx}.self_attn.repeat_kv",
                        module=mod,
                        inputs=[k_proj, v_proj],
                        outputs=[
                            (f"{pfx}.attn.k_rep", "activation", tokens * layer.q_dim * self.c_bytes, (tokens, layer.q_dim), self.p.compute_dtype),
                            (f"{pfx}.attn.v_rep", "activation", tokens * layer.q_dim * self.c_bytes, (tokens, layer.q_dim), self.p.compute_dtype),
                        ],
                    )
                    k_in, v_in = k_rep, v_rep
                    kv_rep_saved = [k_rep, v_rep]
                att_shape = (b, n_heads, s_local, s_local)
                att_elem = b * n_heads * s_local * s_local
                scores = self.g.temp(
                    f"{pfx}.self_attn.scores",
                    att_elem * self.c_bytes,
                    module=mod,
                    inputs=[q_proj, k_in],
                    shape=att_shape,
                    dtype=self.p.compute_dtype,
                )
                probs_fp32_id = self.g.temp(
                    f"{pfx}.self_attn.softmax",
                    att_elem * 4,
                    module=mod,
                    inputs=[scores],
                    shape=att_shape,
                    dtype="fp32",
                )
                if self.c_bytes != 4:
                    probs_comp_id = self.g.temp(
                        f"{pfx}.self_attn.cast",
                        att_elem * self.c_bytes,
                        module=mod,
                        inputs=[probs_fp32_id],
                        shape=att_shape,
                        dtype=self.p.compute_dtype,
                    )
                else:
                    probs_comp_id = probs_fp32_id
                ctx = self.g.temp(
                    f"{pfx}.self_attn.value",
                    tokens * layer.q_dim * self.c_bytes,
                    module=mod,
                    inputs=[probs_comp_id, v_in],
                    shape=(tokens, layer.q_dim),
                    dtype=self.p.compute_dtype,
                )
                attn_core_saved = [x for x in (probs_fp32_id, probs_comp_id if probs_comp_id != probs_fp32_id else None, ctx) if x is not None]
                attn_core_out = ctx
            else:
                lse_bytes = tokens * n_heads * 4
                qsa_bytes = (tokens * 256 * 2) if layer.qsa_index_dim > 0 else 0
                attn_core = self.g.emit(
                    f"{pfx}.self_attn.flash",
                    module=mod,
                    inputs=[q_proj, k_proj, v_proj],
                    outputs=[
                        (f"{pfx}.attn.softmax_lse", "activation", lse_bytes, (tokens, n_heads), "fp32"),
                        (f"{pfx}.attn.ctx", "activation", tokens * layer.q_dim * self.c_bytes, (tokens, layer.q_dim), self.p.compute_dtype),
                        (f"{pfx}.attn.qsa_index", "activation", qsa_bytes, (tokens, 256), "bf16"),
                    ],
                )
                attn_core_saved = list(attn_core)
                attn_core_out = attn_core[1]
            attn_out = self.g.temp(f"{pfx}.self_attn.o_proj", tokens * h * self.c_bytes, module=mod, inputs=[attn_core_out, *weight_ids])
            attn_saved.extend([x for x in [q_proj, *kv_rep_saved, *attn_core_saved, attn_out] if x is not None])

        # Residual 1 (+ Hyper-Connection mix if hc > 1)
        res1 = self.g.temp(
            f"{pfx}.res1",
            self._boundary_bytes(tokens),
            module=mod,
            inputs=[x_id, attn_out, *weight_ids],
            category="activation",
            shape=(tokens, in_width),
            dtype=self.p.compute_dtype,
        )
        attn_saved.append(res1)

        # Post-attention RMSNorm
        norm2_out, norm2_saved = self._emit_rmsnorm(
            f"{pfx}.post_attention_layernorm", mod, res1, weight_ids, tokens, in_width, layer.norm_fp32_upcast, save_out=True
        )
        mlp_saved: List[int] = [res1, *norm2_saved]

        if layer.has_moe:
            routed_tokens = tokens * max(1, layer.top_k)
            dispatched = self.g.temp(
                f"{pfx}.moe.topk_dispatch",
                routed_tokens * h * self.c_bytes,
                module=mod,
                inputs=[norm2_out, *weight_ids],
            )
            if dispatched is not None:
                mlp_saved.append(dispatched)
            if self.p.ep_size > 1 and ep_runtime is not None and not recompute:
                dispatched = ep_runtime.all_to_all(f"{pfx}.ep.dispatch", mod, dispatched, routed_tokens * h * self.c_bytes)
                if dispatched is not None:
                    mlp_saved.append(dispatched)
            wide_bytes = routed_tokens * layer.moe_ffn_dim * self.c_bytes
            gate_up = self.g.temp(f"{pfx}.moe.gate_up", 2 * wide_bytes, module=mod, inputs=[dispatched, *weight_ids])
            silu = self.g.temp(f"{pfx}.moe.silu_mul", wide_bytes, module=mod, inputs=[gate_up])
            down = self.g.temp(f"{pfx}.moe.down_proj", routed_tokens * h * self.c_bytes, module=mod, inputs=[silu, *weight_ids])
            if self.p.ep_size > 1 and ep_runtime is not None and not recompute:
                down = ep_runtime.all_to_all(f"{pfx}.ep.combine", mod, down, routed_tokens * h * self.c_bytes)
            # Shared expert
            if layer.shared_expert_ffn_dim > 0:
                sh_wide = tokens * layer.shared_expert_ffn_dim * self.c_bytes
                sh_out = self.g.temp(f"{pfx}.shared_expert", 3 * sh_wide + tokens * h * self.c_bytes, module=mod, inputs=[norm2_out, *weight_ids])
                mlp_saved.append(sh_out)
            mlp_saved.extend([x for x in [gate_up, silu, down] if x is not None])
            mlp_out_src = down
        elif layer.mlp_type == "gelu_2proj":
            wide_bytes = tokens * layer.ffn_dim * self.c_bytes
            fc1 = self.g.temp(f"{pfx}.mlp.fc1", wide_bytes, module=mod, inputs=[norm2_out, *weight_ids])
            act = self.g.temp(f"{pfx}.mlp.gelu", wide_bytes, module=mod, inputs=[fc1])
            down = self.g.temp(f"{pfx}.mlp.fc2", tokens * h * self.c_bytes, module=mod, inputs=[act, *weight_ids])
            mlp_saved.extend([x for x in [fc1, act] if x is not None])
            mlp_out_src = down
        else:
            wide_bytes = tokens * layer.ffn_dim * self.c_bytes
            gate = self.g.temp(f"{pfx}.mlp.gate_proj", wide_bytes, module=mod, inputs=[norm2_out, *weight_ids])
            up = self.g.temp(f"{pfx}.mlp.up_proj", wide_bytes, module=mod, inputs=[norm2_out, *weight_ids])
            silu = self.g.temp(f"{pfx}.mlp.silu_mul", wide_bytes, module=mod, inputs=[gate, up])
            down = self.g.temp(f"{pfx}.mlp.down_proj", tokens * h * self.c_bytes, module=mod, inputs=[silu, *weight_ids])
            mlp_saved.extend([x for x in [gate, up, silu, down] if x is not None])
            mlp_out_src = down

        y = self.g.temp(
            f"{pfx}.res2",
            self._boundary_bytes(tokens),
            module=mod,
            inputs=[res1, mlp_out_src, *weight_ids],
            category="activation",
            shape=(tokens, in_width),
            dtype=self.p.compute_dtype,
        )

        # In simple_transformer/non-checkpointed mode, intermediate output `down` not saved for backward dies if not needed
        return y, {
            "attn": [x for x in attn_saved if x is not None],
            "mlp": [x for x in mlp_saved if x is not None],
            "probs_fp32": probs_fp32_id,
            "probs_compute": probs_comp_id,
        }

    def backward_layer(
        self,
        layer: LayerSpec,
        dy_id: Optional[int],
        ckpt_id: Optional[int],
        saved: Optional[Dict[str, object]],
        weight_ids: List[int],
        mlp_grad_bytes: int,
        seq_len: int,
        *,
        attn_grad_bytes: int = 0,
        expert_grad_bytes: int = 0,
        is_checkpointed: bool = True,
        ep_runtime=None,
    ) -> Tuple[Optional[int], List[int], List[int]]:
        """Execute reverse-mode backward for one Transformer/Hybrid-MoE layer."""
        tokens = self._tokens(seq_len)
        h = self.m.hidden_size
        hc = layer.hc_count
        mod = f"layer.{layer.index}"

        if is_checkpointed:
            y_rec, rec_dict = self.forward_layer(layer, ckpt_id, weight_ids, seq_len, recompute=True, ep_runtime=None)
            _ = y_rec
            src_dict = rec_dict
        else:
            assert saved is not None
            src_dict = saved

        saved_attn = list(src_dict["attn"])  # type: ignore[arg-type]
        saved_mlp = list(src_dict["mlp"])  # type: ignore[arg-type]
        probs_fp32_id = src_dict.get("probs_fp32") if isinstance(src_dict, dict) else None
        probs_comp_id = src_dict.get("probs_compute") if isinstance(src_dict, dict) else None

        # Qwen4 Hyper-Connection backward runs FP32 RMSNorm gradients on [tokens, H*hc] (9 live FP32 buffers peak)
        extra_norm_fp32: List[int] = []
        if layer.norm_fp32_upcast and hc > 1:
            # 5 additional FP32 RMSNorm backward/HC buffers overlap with forward's 4 FP32 norm buffers -> 9 total
            for k in range(5):
                tid = self.g.temp(
                    f"{mod}.bwd.hc_norm_fp32_{k}",
                    tokens * h * hc * 4,
                    module=mod,
                    inputs=[dy_id, *saved_mlp],
                    category="activation",
                    shape=(tokens, h * hc),
                    dtype="fp32",
                )
                if tid is not None:
                    extra_norm_fp32.append(tid)

        # MLP backward
        mlp_bwd_inputs = [dy_id, *weight_ids, *saved_mlp, *extra_norm_fp32]
        mlp_temps: List[Tuple[str, str, int, Tuple[int, ...], str]] = []
        if layer.has_moe:
            routed_tokens = tokens * max(1, layer.top_k)
            if self.p.ep_size > 1 and ep_runtime is not None:
                dy_id = ep_runtime.all_to_all(f"{mod}.bwd.ep_dispatch_grad", mod, dy_id, routed_tokens * h * self.c_bytes)
            local_experts = max(1, layer.num_experts // max(1, self.p.ep_size))
            # grouped_matmul.backward creates weight-transpose scratch for local gate_up_proj
            gmm_transpose = local_experts * 2 * layer.moe_ffn_dim * h * self.c_bytes
            mlp_temps.append((f"{mod}.bwd.gmm_transpose", "workspace", gmm_transpose, (local_experts, h, 2 * layer.moe_ffn_dim), self.p.compute_dtype))
            mlp_temps.append((f"{mod}.bwd.d_gate_up", "activation", 2 * routed_tokens * layer.moe_ffn_dim * self.c_bytes, (routed_tokens, 2 * layer.moe_ffn_dim), self.p.compute_dtype))
            mlp_temps.append((f"{mod}.bwd.d_routed", "activation", routed_tokens * h * self.c_bytes, (routed_tokens, h), self.p.compute_dtype))
        else:
            mlp_temps.append((f"{mod}.bwd.d_ffn", "activation", tokens * layer.ffn_dim * self.c_bytes, (tokens, layer.ffn_dim), self.p.compute_dtype))

        if self.p.op_workspace_bytes > 0:
            mlp_temps.append((f"{mod}.bwd.op_workspace", "workspace", self.p.op_workspace_bytes, (self.p.op_workspace_bytes,), "uint8"))

        # Emit parameter full gradients (`full_grad`) if trainable
        if expert_grad_bytes > 0:
            mlp_temps.append((f"{mod}.experts.dw", "full_grad", expert_grad_bytes, (expert_grad_bytes // self.c_bytes,), self.p.compute_dtype))
        if mlp_grad_bytes > 0:
            mlp_temps.append((f"{mod}.mlp.dw", "full_grad", mlp_grad_bytes, (mlp_grad_bytes // self.c_bytes,), self.p.compute_dtype))
        mlp_temps.append((f"{mod}.bwd.d_residual", "activation", self._boundary_bytes(tokens), (tokens, h * hc), self.p.compute_dtype))

        mlp_outs = self.g.emit(f"{mod}.mlp.backward", module=mod, inputs=mlp_bwd_inputs, outputs=mlp_temps)
        idx = len(mlp_outs) - 1
        d_res = mlp_outs[idx]
        exp_dw_id: Optional[int] = None
        mlp_dw_id: Optional[int] = None
        if mlp_grad_bytes > 0:
            idx -= 1
            mlp_dw_id = mlp_outs[idx]
            self.g.blocks[mlp_dw_id].pinned = True
        if expert_grad_bytes > 0:
            idx -= 1
            exp_dw_id = mlp_outs[idx]
            self.g.blocks[exp_dw_id].pinned = True

        if layer.has_moe and self.p.ep_size > 1 and ep_runtime is not None:
            d_res = ep_runtime.all_to_all(f"{mod}.bwd.ep_return_grad", mod, d_res, tokens * max(1, layer.top_k) * h * self.c_bytes)

        # Attention backward
        attn_dw_id: Optional[int] = None
        if self.p.attention_impl == "eager" and layer.attention_type in ("full", "mla") and probs_fp32_id is not None:
            b = self.p.micro_batch_size
            s_local = max(1, seq_len // max(1, self.p.cp_size))
            n_heads = layer.num_attention_heads if layer.num_attention_heads > 0 else (
                max(1, layer.v_dim // 128) if layer.attention_type == "mla" else max(1, layer.q_dim // 128)
            )
            att_elem = b * n_heads * s_local * s_local
            att_shape = (b, n_heads, s_local, s_local)
            exclude_probs = {x for x in (probs_fp32_id, probs_comp_id) if isinstance(x, int)}
            attn_rest = [x for x in saved_attn if x not in exclude_probs]

            val_inputs = [d_res, *attn_rest]
            if isinstance(probs_comp_id, int):
                val_inputs.append(probs_comp_id)
            d_probs_comp = self.g.temp(
                f"{mod}.attention.value.backward",
                att_elem * self.c_bytes,
                module=mod,
                inputs=val_inputs,
                category="activation",
                shape=att_shape,
                dtype=self.p.compute_dtype,
            )
            if self.c_bytes != 4:
                d_probs_fp32 = self.g.temp(
                    f"{mod}.attention.cast.backward",
                    att_elem * 4,
                    module=mod,
                    inputs=[d_probs_comp],
                    category="activation",
                    shape=att_shape,
                    dtype="fp32",
                )
            else:
                d_probs_fp32 = d_probs_comp

            d_scores_fp32 = self.g.temp(
                f"{mod}.attention.softmax.backward",
                att_elem * 4,
                module=mod,
                inputs=[x for x in (d_probs_fp32, probs_fp32_id) if isinstance(x, int)],
                category="activation",
                shape=att_shape,
                dtype="fp32",
            )
            qk_temps: List[Tuple[str, str, int, Tuple[int, ...], str]] = []
            if layer.attention_type == "mla":
                qk_temps.append((f"{mod}.bwd.mla_dqkv", "activation", tokens * (layer.q_dim + layer.v_dim + layer.kv_dim) * self.c_bytes, (tokens,), self.p.compute_dtype))
            else:
                qk_temps.append((f"{mod}.bwd.d_qkv", "activation", tokens * (layer.q_dim + 2 * layer.kv_dim) * self.c_bytes, (tokens,), self.p.compute_dtype))
            if attn_grad_bytes > 0:
                qk_temps.append((f"{mod}.attn.dw", "full_grad", attn_grad_bytes, (attn_grad_bytes // self.c_bytes,), self.p.compute_dtype))
            qk_temps.append((f"{mod}.bwd.dx", "activation", self._boundary_bytes(tokens), (tokens, h * hc), self.p.compute_dtype))
            attn_outs = self.g.emit(
                f"{mod}.attention.qk_o.backward",
                module=mod,
                inputs=[x for x in (d_res, d_scores_fp32, *attn_rest, *weight_ids) if x is not None],
                outputs=qk_temps,
            )
            if attn_grad_bytes > 0:
                attn_dw_id = attn_outs[-2]
                self.g.blocks[attn_dw_id].pinned = True
            dx = attn_outs[-1]
        else:
            attn_bwd_temps: List[Tuple[str, str, int, Tuple[int, ...], str]] = []
            if layer.attention_type == "linear":
                qkv_dim = 2 * layer.linear_k_dim + layer.linear_v_dim
                b = self.p.micro_batch_size
                s_local = max(1, seq_len // max(1, self.p.cp_size))
                num_chunks = max(1, (s_local + 63) // 64)
                v_heads = max(1, layer.linear_v_dim // 128)
                # GDN backward materializes d_q, d_k, d_v, d_g, d_beta, and chunked dS gradients
                gdn_bwd_bytes = (
                    tokens * (4 * layer.linear_v_dim + 2 * qkv_dim) * 4
                    + b * v_heads * num_chunks * 128 * 128 * 4
                )
                attn_bwd_temps.append((f"{mod}.bwd.gdn_dstate", "activation", gdn_bwd_bytes, (tokens,), "fp32"))
            elif layer.attention_type == "mla":
                attn_bwd_temps.append((f"{mod}.bwd.mla_dqkv", "activation", tokens * (layer.q_dim + layer.v_dim + layer.kv_dim) * self.c_bytes, (tokens,), self.p.compute_dtype))
            else:
                attn_bwd_temps.append((f"{mod}.bwd.d_qkv", "activation", tokens * (layer.q_dim + 2 * layer.kv_dim) * self.c_bytes, (tokens,), self.p.compute_dtype))
            if attn_grad_bytes > 0:
                attn_bwd_temps.append((f"{mod}.attn.dw", "full_grad", attn_grad_bytes, (attn_grad_bytes // self.c_bytes,), self.p.compute_dtype))
            attn_bwd_temps.append((f"{mod}.bwd.dx", "activation", self._boundary_bytes(tokens), (tokens, h * hc), self.p.compute_dtype))

            attn_outs = self.g.emit(
                f"{mod}.attention.backward",
                module=mod,
                inputs=[d_res, *saved_attn, *weight_ids],
                outputs=attn_bwd_temps,
            )
            if attn_grad_bytes > 0:
                attn_dw_id = attn_outs[-2]
                self.g.blocks[attn_dw_id].pinned = True
            dx = attn_outs[-1]

        non_expert_grads = [x for x in (mlp_dw_id, attn_dw_id) if x is not None]
        expert_grads = [exp_dw_id] if exp_dw_id is not None else []
        return dx, non_expert_grads, expert_grads

    def forward_and_backward_loss(
        self,
        x_id: Optional[int],
        labels_id: int,
        norm_w_ids: List[int],
        head_w_ids: List[int],
        head_grad_bytes: int,
        norm_grad_bytes: int,
        fsdp_runtime,
        seq_len: int,
        *,
        pre_head_unsharded: Optional[List[int]] = None,
    ) -> Tuple[Optional[int], List[int], List[int]]:
        """Model final_norm + lm_head + Raw CE or Chunked CCE backward."""
        tokens = self._tokens(seq_len)
        h = self.m.hidden_size
        v = self.m.vocab_size
        hc = self.m.hc_count

        # In simple_transformer without vocab (v == 0), loss is out.square().mean() directly (no final_norm)
        if v <= 0:
            sq = self.g.temp("loss.square_mean", self._hidden_bytes(tokens), module="loss", inputs=[x_id], category="loss_buf")
            self.g.phase = "backward"
            dx = self.g.temp("loss.backward", self._hidden_bytes(tokens), module="loss", inputs=[sq], category="activation")
            return dx, [], []

        # final_norm forward
        hidden, norm_saved = self._emit_rmsnorm(
            "final_norm",
            "norm",
            x_id,
            norm_w_ids,
            tokens,
            h * hc if hc > 1 else h,
            any(l.norm_fp32_upcast for l in self.m.layers),
            save_out=True,
        )

        logits_bf16_bytes = tokens * v * self.c_bytes
        logits_fp32_bytes = tokens * v * 4
        head_unit = "embedding" if self.m.tie_word_embeddings else "lm_head"
        head_comm: List[int] = []

        if self.p.loss_impl == "raw_ce":
            # Forward: lm_head -> logits -> optional reshard -> logits.float() -> log_softmax -> nll_loss
            logits = self.g.temp("lm_head.forward", logits_bf16_bytes, module="lm_head", inputs=[hidden, *head_w_ids], category="logits", dtype=self.p.compute_dtype)
            if self.p.release_logits_before_backward and logits is not None and self.c_bytes != 4:
                self.g.blocks[logits].pinned = True
            if self.p.release_logits_before_backward and self.p.reshard_after_forward and fsdp_runtime is not None and head_w_ids:
                fsdp_runtime.reshard(head_unit, head_w_ids, [])
                head_w_ids = []
            up = logits if self.c_bytes == 4 else self.g.temp("logits.float", logits_fp32_bytes, module="loss", inputs=[logits], category="logits", dtype="fp32")
            probs = self.g.temp("log_softmax.forward", logits_fp32_bytes, module="loss", inputs=[up], category="loss_buf", dtype="fp32")
            loss = self.g.temp("nll_loss.forward", 4, module="loss", inputs=[probs, labels_id], category="loss_buf", dtype="fp32")

            if self.p.release_logits_before_backward and logits is not None and self.c_bytes != 4:
                self.g.release("loss.release_logits", [logits], module="loss", external=True)

            self.g.phase = "backward"
            prefetched_extra: List[int] = []
            if self.p.bwd_prefetch > 0 and fsdp_runtime is not None and not (
                self.p.release_logits_before_backward and self.p.reshard_after_forward
            ):
                prefetched_extra = fsdp_runtime.prefetch_unit(head_unit)

            dp = self.g.temp("nll_loss.backward", logits_fp32_bytes, module="loss", inputs=[loss, labels_id], category="loss_buf", dtype="fp32")
            # At LogSoftmaxBackward0: if caller kept logits, logits stays concurrent with probs/dp/dl
            dl_inputs = [dp, probs] if self.p.release_logits_before_backward else [dp, probs, logits]
            dl = self.g.temp("log_softmax.backward", logits_fp32_bytes, module="loss", inputs=dl_inputs, category="loss_buf", dtype="fp32")
            dl_cast = dl if self.c_bytes == 4 else self.g.temp("logits.cast_backward", logits_bf16_bytes, module="loss", inputs=[dl], category="logits", dtype=self.p.compute_dtype)

            if self.p.release_logits_before_backward and self.p.reshard_after_forward and fsdp_runtime is not None and not head_w_ids:
                head_w_ids, head_comm = fsdp_runtime.unshard(head_unit)

            emit_head_g = self.p.trainable_scope in ("full", "head_only") and head_grad_bytes > 0
            head_outs = self.g.emit(
                "lm_head.backward",
                module="lm_head",
                inputs=[dl_cast, *head_w_ids, hidden, *prefetched_extra],
                outputs=[
                    ("head.dx", "activation", self._hidden_bytes(tokens), (tokens, h), self.p.compute_dtype),
                    *([("lm_head.dw", "full_grad", head_grad_bytes, (v, h), self.p.compute_dtype)] if emit_head_g else []),
                ],
            )
            dh = head_outs[0]
            head_grads = head_outs[1:]
        else:
            prefetched_extra = []
            # Chunked Cross-Entropy (CCE): forward keeps tile buffer; backward allocates dual lm_head dW buffers
            tile_bytes = min(tokens, self.p.cce_tile_tokens) * v * 4
            loss_id, _ = self.g.emit(
                "chunked_cce.forward",
                module="loss",
                inputs=[hidden, *head_w_ids, labels_id],
                outputs=[
                    ("cce.loss", "loss_buf", 4, (1,), "fp32"),
                    ("cce.tile", "loss_buf", tile_bytes, (min(tokens, self.p.cce_tile_tokens), v), "fp32"),
                ],
            )
            self.g.phase = "backward"
            emit_head_g = self.p.trainable_scope in ("full", "head_only") and head_grad_bytes > 0
            cce_outs: List[Tuple[str, str, int, Tuple[int, ...], str]] = [
                ("head.dx", "activation", self._hidden_bytes(tokens), (tokens, h), self.p.compute_dtype),
                ("cce.bwd_tiles", "loss_buf", 3 * tile_bytes, (3, min(tokens, self.p.cce_tile_tokens), v), "fp32"),
            ]
            if emit_head_g:
                # Snapshot evidence (S6): chunkloss_cce_kernels.backward allocates 2x lm_head grad buffers concurrently
                cce_outs.append(("lm_head.dw", "full_grad", head_grad_bytes, (v, h), self.p.compute_dtype))
                cce_outs.append(("cce.dw_scratch", "loss_buf", head_grad_bytes, (v, h), self.p.compute_dtype))
            bwd_res = self.g.emit(
                "chunked_cce.backward",
                module="lm_head",
                inputs=[hidden, *head_w_ids, loss_id, labels_id],
                outputs=cce_outs,
            )
            dh = bwd_res[0]
            head_grads = [bwd_res[2]] if emit_head_g else []

        # Reduce lm_head gradients via FSDP2 runtime
        if fsdp_runtime is not None:
            fsdp_runtime.post_backward(head_unit, head_grads, head_w_ids, comm_ids=head_comm, prefetched_ids=prefetched_extra)
        # Release any trailing forward AllGather comm buffer from top layer after CCE/lm_head
        if pre_head_unsharded:
            self.g.release("fsdp.release_pre_head_comm", pre_head_unsharded, module="lm_head", external=True)

        # final_norm backward
        emit_norm_g = self.p.trainable_scope == "full" and norm_grad_bytes > 0
        norm_outs = self.g.emit(
            "final_norm.backward",
            module="norm",
            inputs=[dh, *norm_saved, *norm_w_ids],
            outputs=[
                ("norm.dx", "activation", self._boundary_bytes(tokens), (tokens, h * hc), self.p.compute_dtype),
                *([("norm.dw", "full_grad", norm_grad_bytes, (h,), self.p.compute_dtype)] if emit_norm_g else []),
            ],
        )
        dx = norm_outs[0]
        norm_grads = norm_outs[1:]
        if fsdp_runtime is not None:
            fsdp_runtime.post_backward("norm", norm_grads, norm_w_ids)
        return dx, head_grads, norm_grads


class ResNetInGraphBuilder:
    """Exact ResNet50 forward + reverse-mode AD computation graph builder."""

    def __init__(self, graph: MemoryGraph, model: ModelSpec, plan: TrainingPlan) -> None:
        self.g = graph
        self.m = model
        self.p = plan
        self._bwd_records: List[dict] = []

    def _shape(self, tid: int) -> Tuple[int, ...]:
        return self.g.blocks[tid].shape

    def _conv2d(self, name: str, x_id: int, w_id: int, stride: int = 1, padding: int = 0) -> int:
        n, _, h, w = self._shape(x_id)
        c_out, _, kh, kw = self._shape(w_id)
        ho = (h + 2 * padding - kh) // stride + 1
        wo = (w + 2 * padding - kw) // stride + 1
        out = self.g.temp(name, n * c_out * ho * wo * 4, module=name, inputs=[x_id, w_id], shape=(n, c_out, ho, wo), dtype="fp32")
        assert out is not None
        self._bwd_records.append({"kind": "conv2d", "name": name, "x_id": x_id, "w_id": w_id, "out_id": out, "saved": [x_id, w_id]})
        return out

    def _bn2d(self, name: str, x_id: int, w_id: int, b_id: int, buf_ids: List[int]) -> int:
        shape = self._shape(x_id)
        n, c, h, w = shape
        out, mean, invstd = self.g.emit(
            name,
            module=name,
            inputs=[x_id, w_id, b_id, *buf_ids],
            outputs=[
                (f"{name}.out", "activation", n * c * h * w * 4, shape, "fp32"),
                (f"{name}.save_mean", "activation", c * 4, (c,), "fp32"),
                (f"{name}.save_invstd", "activation", c * 4, (c,), "fp32"),
            ],
        )
        self._bwd_records.append(
            {"kind": "bn2d", "name": name, "x_id": x_id, "w_id": w_id, "b_id": b_id, "out_id": out, "saved": [x_id, w_id, mean, invstd]}
        )
        return out

    def _relu(self, name: str, x_id: int) -> int:
        if self.p.inplace_relu:
            self.g.emit(f"{name}(inplace)", module=name, inputs=[x_id])
            self._bwd_records.append({"kind": "relu_inplace", "name": name, "x_id": x_id, "out_id": x_id, "saved": [x_id]})
            return x_id
        shape = self._shape(x_id)
        numel = 1
        for d in shape:
            numel *= d
        out = self.g.temp(name, numel * 4, module=name, inputs=[x_id], shape=shape, dtype="fp32")
        assert out is not None
        self._bwd_records.append({"kind": "relu", "name": name, "x_id": x_id, "out_id": out, "saved": [out]})
        return out

    def _maxpool(self, name: str, x_id: int) -> int:
        n, c, h, w = self._shape(x_id)
        ho = (h + 2 - 3) // 2 + 1
        wo = (w + 2 - 3) // 2 + 1
        out, idx = self.g.emit(
            name,
            module=name,
            inputs=[x_id],
            outputs=[
                (f"{name}.out", "activation", n * c * ho * wo * 4, (n, c, ho, wo), "fp32"),
                (f"{name}.indices", "activation", n * c * ho * wo * 8, (n, c, ho, wo), "int64"),
            ],
        )
        self._bwd_records.append({"kind": "maxpool", "name": name, "x_id": x_id, "out_id": out, "saved": [x_id, idx]})
        return out

    def _add(self, name: str, a_id: int, b_id: int) -> int:
        self.g.emit(f"{name}(inplace)", module=name, inputs=[a_id, b_id])
        self._bwd_records.append({"kind": "add", "name": name, "a_id": a_id, "b_id": b_id, "out_id": a_id, "saved": []})
        return a_id

    def _avgpool_and_fc(self, x_id: int, fc_w: int, fc_b: int) -> int:
        n, c, _, _ = self._shape(x_id)
        pooled = self.g.temp("avgpool", n * c * 4, module="avgpool", inputs=[x_id], shape=(n, c, 1, 1), dtype="fp32")
        assert pooled is not None
        self._bwd_records.append({"kind": "avgpool", "name": "avgpool", "x_id": x_id, "out_id": pooled, "saved": [x_id]})
        self.g.emit("flatten(view)", module="flatten", inputs=[pooled])
        self._bwd_records.append({"kind": "view", "name": "flatten", "x_id": pooled, "out_id": pooled, "saved": []})
        c_out = self._shape(fc_w)[0]
        logits = self.g.temp("fc", n * c_out * 4, module="fc", inputs=[pooled, fc_w, fc_b], shape=(n, c_out), dtype="fp32")
        assert logits is not None
        self._bwd_records.append({"kind": "linear", "name": "fc", "x_id": pooled, "w_id": fc_w, "b_id": fc_b, "out_id": logits, "saved": [pooled, fc_w]})
        return logits

    def run_step(self, param_blocks: Dict[str, int], buffer_blocks: Dict[str, int]) -> Tuple[Dict[str, int], List[int]]:
        self._bwd_records.clear()
        in_shape = self.m.input_shape
        in_bytes = 1
        for d in in_shape:
            in_bytes *= d
        in_bytes *= 4
        tgt_shape = (in_shape[0], self.m.num_classes)
        tgt_bytes = in_shape[0] * self.m.num_classes * 4

        self.g.phase = "forward"
        x_id = self.g.temp("step.input", in_bytes, module="data", category="input", shape=in_shape, dtype="fp32", external=True, pinned=True)
        y_id = self.g.temp("step.target", tgt_bytes, module="data", category="input", shape=tgt_shape, dtype="fp32", external=True, pinned=True)
        assert x_id is not None and y_id is not None

        def bn_bufs(p: str) -> List[int]:
            return [buffer_blocks[f"{p}.running_mean"], buffer_blocks[f"{p}.running_var"], buffer_blocks[f"{p}.num_batches_tracked"]]

        x = self._conv2d("conv1", x_id, param_blocks["conv1.weight"], stride=2, padding=3)
        x = self._bn2d("bn1", x, param_blocks["bn1.weight"], param_blocks["bn1.bias"], bn_bufs("bn1"))
        x = self._relu("relu", x)
        x = self._maxpool("maxpool", x)

        stages = [("layer1", 3, 1), ("layer2", 4, 2), ("layer3", 6, 2), ("layer4", 3, 2)]
        for s_name, blocks, s_stride in stages:
            for b in range(blocks):
                pfx = f"{s_name}.{b}"
                identity = x
                b_stride = s_stride if b == 0 else 1
                out = self._conv2d(f"{pfx}.conv1", x, param_blocks[f"{pfx}.conv1.weight"], stride=1, padding=0)
                out = self._bn2d(f"{pfx}.bn1", out, param_blocks[f"{pfx}.bn1.weight"], param_blocks[f"{pfx}.bn1.bias"], bn_bufs(f"{pfx}.bn1"))
                out = self._relu(f"{pfx}.relu1", out)
                out = self._conv2d(f"{pfx}.conv2", out, param_blocks[f"{pfx}.conv2.weight"], stride=b_stride, padding=1)
                out = self._bn2d(f"{pfx}.bn2", out, param_blocks[f"{pfx}.bn2.weight"], param_blocks[f"{pfx}.bn2.bias"], bn_bufs(f"{pfx}.bn2"))
                out = self._relu(f"{pfx}.relu2", out)
                out = self._conv2d(f"{pfx}.conv3", out, param_blocks[f"{pfx}.conv3.weight"], stride=1, padding=0)
                out = self._bn2d(f"{pfx}.bn3", out, param_blocks[f"{pfx}.bn3.weight"], param_blocks[f"{pfx}.bn3.bias"], bn_bufs(f"{pfx}.bn3"))
                if f"{pfx}.downsample.0.weight" in param_blocks:
                    identity = self._conv2d(f"{pfx}.downsample.0", x, param_blocks[f"{pfx}.downsample.0.weight"], stride=b_stride, padding=0)
                    identity = self._bn2d(f"{pfx}.downsample.1", identity, param_blocks[f"{pfx}.downsample.1.weight"], param_blocks[f"{pfx}.downsample.1.bias"], bn_bufs(f"{pfx}.downsample.1"))
                out = self._add(f"{pfx}.add", out, identity)
                x = self._relu(f"{pfx}.relu3", out)

        logits = self._avgpool_and_fc(x, param_blocks["fc.weight"], param_blocks["fc.bias"])
        if self.p.inference_only:
            self.g.release("eval_cleanup", [x_id, y_id], external=True)
            return {}, []

        # Loss + reverse-mode AD
        self.g.phase = "backward"
        loss, log_probs = self.g.emit(
            "cross_entropy_loss",
            module="loss",
            inputs=[logits, y_id],
            outputs=[
                ("ce.loss", "loss_buf", 4, (1,), "fp32"),
                ("ce.log_probs", "loss_buf", tgt_bytes, tgt_shape, "fp32"),
            ],
        )
        d_logits = self.g.temp("bwd.d_logits", tgt_bytes, module="loss", inputs=[logits, y_id, log_probs], category="activation", shape=tgt_shape, dtype="fp32")
        assert d_logits is not None

        grad_map: Dict[int, int] = {logits: d_logits}
        param_grads: Dict[str, int] = {}

        def _bytes_of(tid: int) -> int:
            return self.g.blocks[tid].nbytes

        for rec in reversed(self._bwd_records):
            out_id = rec["out_id"]
            d_out = grad_map.pop(out_id, None)
            if d_out is None:
                continue
            kind = rec["kind"]
            if kind == "view":
                grad_map[rec["x_id"]] = d_out
                self.g.emit(f"bwd:{rec['name']}(view)", module=rec["name"], inputs=[d_out])
                continue
            if kind == "add":
                # Accumulate into a_id and b_id
                self._acc_grad(grad_map, rec["a_id"], d_out, rec["name"])
                db = self.g.temp(f"bwd:{rec['name']}.db", _bytes_of(d_out), module=rec["name"], inputs=[d_out], shape=self._shape(d_out), dtype="fp32")
                assert db is not None
                self._acc_grad(grad_map, rec["b_id"], db, rec["name"])
                continue

            outs: List[Tuple[str, str, int, Tuple[int, ...], str]] = [
                (f"bwd.{rec['name']}.dx", "activation", _bytes_of(rec["x_id"]), self._shape(rec["x_id"]), "fp32")
            ]
            w_name = None
            b_name = None
            if kind in ("conv2d", "linear", "bn2d"):
                w_id = rec["w_id"]
                w_name = self.g.blocks[w_id].name
                outs.append((f"grad.{w_name}", "gradient", _bytes_of(w_id), self._shape(w_id), "fp32"))
                if rec.get("b_id") is not None:
                    b_id = rec["b_id"]
                    b_name = self.g.blocks[b_id].name
                    outs.append((f"grad.{b_name}", "gradient", _bytes_of(b_id), self._shape(b_id), "fp32"))

            res = self.g.emit(
                f"bwd:{rec['name']}",
                module=rec["name"],
                inputs=[d_out, *rec["saved"]],
                outputs=outs,
            )
            # Mark parameter grads as pinned so they live until zero_grad!
            for idx_g, bid in enumerate(res[1:]):
                self.g.blocks[bid].pinned = True
                pname = w_name if idx_g == 0 else b_name
                if pname:
                    param_grads[pname] = bid
            self._acc_grad(grad_map, rec["x_id"], res[0], rec["name"])

        return param_grads, [x_id, y_id]

    def _acc_grad(self, grad_map: Dict[int, int], fwd_tid: int, new_d: int, name: str) -> None:
        if fwd_tid not in grad_map:
            grad_map[fwd_tid] = new_d
            return
        prev = grad_map[fwd_tid]
        summed = self.g.temp(
            f"bwd:acc_{name}",
            self.g.blocks[fwd_tid].nbytes,
            module=name,
            inputs=[prev, new_d],
            shape=self._shape(fwd_tid),
            dtype="fp32",
        )
        assert summed is not None
        grad_map[fwd_tid] = summed
