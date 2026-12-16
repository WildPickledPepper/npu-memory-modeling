# Supported Models, Computation Graph AD, and Off-Graph Runtime Rules

## 1. Open-Source Model Parser (`src/mempred/model_parser.py`)

Supported `model_type` families from HuggingFace `config.json`:
- Dense / GQA Decoders: `qwen2`, `qwen3`, `llama`, `mistral` (exact `num_attention_heads`, `num_key_value_heads`, `head_dim`, attention/MLP bias, QK-Norm, `tie_word_embeddings`).
- Sparse MoE: `qwen3_moe` (`num_experts`, `first_k_dense_replace`, shared experts).
- Hybrid Linear/Full + MoE + Multimodal: `qwen4_moe`, `qwen3_5` (Gated DeltaNet `linear_attn` + QSA full attention + `hc_count` Hyper-Connection + ViT vision tower + host PLE N-gram).
- DeepSeek MLA + MoE: `deepseek_v2`, `deepseek_v3`, `deepseek_v4` (`q_lora_rank`, `kv_lora_rank`, `qk_nope_head_dim`, `qk_rope_head_dim`, `v_head_dim`).
- Vision & Synthetic Baselines: `resnet` (ResNet50 with exact BN/conv graph & in-place ReLU AD), `simple_transformer` (2-proj GELU Transformer).

Pure AST Source Inspection (`inspect_modeling_source`):
- Parses `modeling_*.py` with `ast.parse` without executing arbitrary Python code.
- Extracts implicit config overrides (e.g. `num_experts`, `ngram_vocab_size_base`, `num_hidden_layers`, `hc_count`) and operator patterns (`RMSNorm` `.float()`, `grouped_matmul`, `chunk_gated_delta_rule`, Hyper-Connection, chunked loss).

## 2. In-Graph Computation & Reverse-Mode AD (`src/mempred/in_graph.py`)

- **Attention**:
  - `attention_impl="eager"`: emits `repeat_kv` (when `n_heads != n_kv`), `scores`, `softmax` (`[B, H, S, S]` FP32), optional `cast`, and `value`; backward executes `value.backward -> cast.backward -> softmax.backward (SoftmaxBackward0, 3x FP32 score tensors peak) -> qk_o.backward`.
  - `attention_impl="flash"`: retains compact `[B, H, S]` FP32 `softmax_lse` (plus QSA index when present).
  - Hybrid `linear` (`chunk_gated_delta_rule`): models chunked FP32 SSM recurrence states, intra-chunk scores, eager causal/decay masks, and backward `dS`/gradient buffers.
  - `qwen` / `hc_count > 1` RMSNorm: captures FP32 upcast intermediates (`x.float()`, `norm(x.float())`, plus 5 backward FP32 buffers for Hyper-Connection boundaries).
- **Split Gradients**: emits per-sublayer `{mod}.experts.dw`, `{mod}.mlp.dw`, `{mod}.attn.dw` (`full_grad`) along the reverse pass rather than keeping monolithic gradients unnecessarily early.
- **Loss**:
  - `loss_impl="raw_ce"`: `lm_head.forward -> logits.float -> log_softmax -> nll_loss` and reverse pass (`3x [B, S, V]` FP32 buffers concurrent at `LogSoftmaxBackward0`); respects `release_logits_before_backward` (caller `del logits` + `reshard_after_forward`).
  - `loss_impl="chunked_cce"`: token-tiled loss (`cce_tile_tokens`) eliminating full `[B, S, V]` logits while modeling concurrent dual `lm_head` gradient buffers during `chunked_cce.backward`.

## 3. Off-Graph Runtime Events (`src/mempred/off_graph.py`, `src/mempred/engine.py`)

- **FSDP2 / HSDP / ZeRO**:
  - `unshard`: H2D staging (if `cpu_offload_params`), cast, `all_gather` comm buffer + `alloc_all_gather_outputs` (`all_gather_dual_buffer`), `fwd_prefetch` / `bwd_prefetch`, `coarse_layer` vs MoE `fine_grained` (`.experts` + `.non_expert`).
  - `post_backward`: reshard unpacked weights -> allocate FP32 `foreach_reduce` (`_to_dtype_if_needed`) **before** waiting on previous unit's async ReduceScatter buffer -> drain prior `_pending_async_reduce` only on heavy collective units (`compute_elements > 4 * hidden_size`) -> allocate `reduce_scatter` output shard & free `full_grad` -> D2H offload or `grad.to_dtype`/`accumulate`.
  - **HSDP Deferred DP Sync**: when `dp_replicas > 1` and `cpu_offload_params=true` (or `hsdp_defer_replica_sync=true`), 1/`fsdp_size` shards remain pinned on device until `hsdp.root_post_backward_final_callback`.
- **Activation Checkpointing & Offload**: `none`, `full_layer`, `selective_linear_only`; `activation_offload=true` offloads boundaries and bounds resident checkpoints to `activation_offload_prefetch_window` (default 2 layers).
- **EP, PP, & Optimizer**: EP All-to-All dispatch/combine buffers (`ep_size > 1`), `1f1b` pipeline schedule across microbatches, cold Step-1 `adam.init_state`, `adamw_foreach` `_foreach_sqrt` scratch, and `zero_grad(set_to_none=True)`.
