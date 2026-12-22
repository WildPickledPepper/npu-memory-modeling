# Source-to-Graph Guide: Building `ModelGraph` from Any Open-Source Code

Instead of hardcoding model templates in Python, `mempred` v2 lets you inspect **any** architecture's actual `config.json`, `modeling_*.py`, and training script and emit a model-agnostic `ModelGraphSpec` JSON (or `ModelGraphBuilder` script).

---

## Agent review

Use `extract-graph --training` for training drafts. For inference, omit the loss. Index model code and the trainer in `extract-facts` and supply `--env-profiles` when the configuration names a profile. Use a fresh working directory outside the Skill.

```bash
python scripts/predict_memory.py review-graph --model-graph draft.json --plan plan.json --facts facts.json --evidence-root INPUT --out checklist.json
```

The agent reads source and repairs a separate working copy. Check every `sites` entry, including the members of repeated groups. Trace actual shapes, precision, storage ownership, saved activations and release points, plus missed operations outside the checklist. Keep unsupported branches in `unknown_items`. Never tune a graph to a measurement. If extraction was rejected, build a graph from the underlying source and use it as the first draft.

Compare the entire entry with the graph even if the signature selects a submodule. For `missing_wrapper/` items, check the input producer, branch guard, wrapper registrations and any prefetch that survives the branch. Restore active modules before regenerating the worksheet. For a remaining gap use `inactive` only with evidence that this workload bypasses the module, or `unresolved` when activity is unknown. A general `checked` decision cannot clear a missing module. Include the launcher configuration in the indexed sources when it changes the active path.

```bash
python scripts/predict_memory.py review-graph --draft draft.json --model-graph revised.json --plan plan.json --facts facts.json --evidence-root INPUT --out final-checks.json
python scripts/predict_memory.py review-graph --draft draft.json --model-graph revised.json --plan plan.json --facts facts.json --evidence-root INPUT --decisions final-checks.json --out reviewed.json
```

Between the commands, fill only `decisions` in `final-checks.json`. For each item set `status` to `checked` or `unresolved`, give a specific `note` and cite `sources` as a list of indexed relative paths with one-based lines, e.g. `["model.py:28"]`. Explain each change from the original draft. Cite the nearest known caller when the callee is unavailable and explain the missing information. A source-line check establishes traceability only. Use `reviewed.json` with the same plan and facts, `--require-graph-review` and the normal framework checks. Inspect `framework_profile.audit.graph_review` and `unknown_items`. Keep draft, revisions, evidence and sealed prediction together. A changed candidate needs review of the affected paths before recommendation.

## 1. Inspecting Source Offline (`inspect-source`)

For supported text decoders, pass this signature to `extract-graph`, `predict` or `search` with `--model-source` and `--model-config`. Replace the example dimensions and flags with the training requirements.

```json
{
  "architecture": "decoder",
  "weight_dtype": "bf16",
  "inputs": {"input_ids": {"dtype": "int64", "shape": [1, 512]}},
  "checkpoint": true,
  "attention": "eager",
  "loss": "cross_entropy",
  "release_logits_before_backward": true
}
```

`--train-script` binds construction and external heads. Use `--config-section`, `--base-model-config`, `--config-source` and repeated `--module-source` for nested configs, overrides and factory definitions. Framework facts still need their own indexed inputs. The decoder graph includes the external aligned token loss when requested. Retain the raw JSON so symbolic batch and sequence dimensions survive candidate changes. Confirm whether the trainer retains logits, uses shifted labels, or computes a tiled loss. Check the `flash` or `eager` choice, `tp_scope` (`all` or `mlp`), `host_ngram` and layer checkpoint boundaries with source.

Inspect `decoder_forward_sites`, all parameter owners and the separate attention and feed-forward paths. The reader recognizes structural patterns and does not execute target code. It assumes no KV cache and a text-only path. Inspect rotary, mask and packing temporaries. Aggregated `custom_op` nodes for routing, gated delta, indexers, hyper-connections or grouped attention require review of their saved tensors and backward scratch. For a rejected or ambiguous path, obtain the missing implementation before declaring coverage.

Try `extract-graph --model-source model.py --model-config config.json --signature signature.json --out graph.json` first. The signature supplies the entry class, weight dtype and named input shapes and dtypes. For direct `predict --model-source`, also specify the external training loss in the signature. Check the emitted parameter names, folded guards and helper calls in manifest notes.

The reader follows same-file submodules, fixed module lists and tensor helpers within one wrap unit. Supported forward expressions include typed casts, per-feature weights, square, last-axis mean with a retained dimension, reciprocal square root, scalar arithmetic, multiplication, views, transposes, batched matmul, softmax and out-of-place dropout. A model can read view dimensions from an earlier tensor's shape. Check each reshape after a transpose. Strided copies are assumptions. Verify separate wrapping, custom autograd, dynamic routing, native kernels and patched implementations independently.

Check `framework_profile.audit.attention_source` when an indexed local Megatron attention implementation includes dropout on both sequence-parallel paths. The predictor can insert it on a missing matmul–softmax–matmul edge for training. Verify the CLI probability. With an unknown probability the estimate assumes active dropout and reports a separate `omit_attention_dropout` trial in `release_impact`. The default logical mask uses one boolean per element. A packed backend mask can differ. Explicit zero probability and fused attention bypass insertion. Compare the supplied and effective graph digests in `audit.graph`.

Record a verified operator layout in the graph node's `attrs.layout` when using [backend workspace records](schema_and_fields.md#backend-allocations). Shape alone cannot establish layout.

Run `predict_memory.py inspect-source --model-source modeling_xyz.py --train-script train.py` to list:
1. **`module_classes`**: exact layer/block class names and inheritance.
2. **`init_modules`**: every `nn.Linear`, `nn.Embedding`, `nn.Conv1d/2d`, `nn.BatchNorm2d`, `nn.LayerNorm`, `nn.RMSNorm`, `nn.Parameter`, and `register_buffer` with AST arguments and line numbers.
3. **`forward_ops`**: explicit FP32 casts (`x.float()`, `softmax(..., dtype=torch.float32)`), `grouped_matmul`, `gated_delta_rule`, `checkpoint`, and `inplace=True` flags.
4. **`config_overrides`** and **`config_keys_accessed`**: silent overrides inside `modeling_*.py` (e.g., overriding `num_experts` or vocabulary sizes) plus every config attribute actually read.

If local `.safetensors` weights are available, run `extract-safetensors` to obtain an authoritative tensor-name/shape/dtype skeleton directly from file headers.

---

## 2. Mapping `__init__` to `manifest.parameters` & `manifest.buffers`

For every trainable/frozen parameter tensor in the model:
- **`name`**: exact module path (`model.layers.0.self_attn.q_proj.weight`).
- **`module_group`**: logical module / wrap unit (`embedding`, `layer.0`, `layer.0.experts`, `norm`, `lm_head`, `conv1`, `layer1.0`, etc.).
- **`shape`**: exact tensor dimensions `[out_features, in_features]` (or 3D `[E, 2*M, H]` for fused MoE experts). You may reference named entries from top-level `"dims": {"H": 896, ...}` or use `"repeat"` blocks with `{i}`.
- **`role`**: one of `"embed"`, `"attn"`, `"mlp"`, `"expert"`, `"norm"`, `"head"`, `"conv"`, `"fc"`, `"vision"`, `"aux"`, `"weight"`.
- **`tied_to` & untied `lm_head` wrap rule**:
  - When `tie_word_embeddings=true` (e.g. Qwen2.5-0.5B), place `lm_head.weight` in `module_group: "embedding"` with `"tied_to": "model.embed_tokens.weight"` and omit a separate `lm_head` wrap unit (`lm_head` block uses `wrap_unit: "embedding"` or shares `embedding` storage cleanly without double-counting).
  - When `tie_word_embeddings=false` (e.g. Llama-3.1, Mistral), place `lm_head.weight` in its own `module_group: "lm_head"` with `"tied_to": null`, and set `"wrap_unit": "lm_head"` on the `lm_head` `ModuleBlock` so FSDP/ZeRO unshards/reshards `lm_head` independently.
- **RoPE `inv_freq` buffer**: if the model uses Rotary Position Embeddings (`rope_dim = int(head_dim * partial_rotary_factor)`), add `"model.rotary_emb.inv_freq"` under `manifest.buffers` with `"module_group": "embedding"`, `"shape": [max(1, rope_dim // 2)]`, `"dtype": "fp32"`, `"persistent": true`.
- **`tp_axis`**: `"col"` for column-parallel (`q/k/v/gate/up/lm_head/embed`), `"row"` for row-parallel (`o_proj/down_proj`), or `null`.
- **`is_expert`**: `true` on expert tensors partitioned across `ep_size`.
- **`host_only`**: `true` for CPU-only lookup tables (e.g. N-gram tables).

---

## 3. Mapping `forward()` to `blocks` and `ops`

Group operations into `ModuleBlock`s aligned with `fully_shard(...)` / ZeRO / `torch.utils.checkpoint` boundaries in the training script:
- **`wrap_unit`**: must match the `module_group` wrapped by `fully_shard` / ZeRO (or `null` for parameter-free blocks such as `loss`).
- **`checkpoint`**: `true` if wrapped by `torch.utils.checkpoint` / `gradient_checkpointing_enable()`. Recomputes `ops` forward during backward while holding only boundary `inputs` (`checkpoint` category).
- **`is_loss_block`**: `true` for the final loss block so `post_forward` does not prematurely reshard weights shared across the forward/loss boundary when applicable.

### Built-In PyTorch ATen Primitives Reference Table

| `op` | `inputs` | `params` / `buffers` | Key `attrs` | Forward Output & Saved-for-Backward Tensors | Backward Outputs |
|---|---|---|---|---|---|
| `embedding` | `(ids,)` | `params: (w,)` | `backward_accum_dtype` (optional, default `null`; set `"fp32"` only if backend kernel allocates FP32 accum workspace) | `(*ids.shape, w[-1])` in `compute_dtype`; saves `ids` | `dw` (`full_grad`), optional `accum_workspace` if `backward_accum_dtype` set |
| `linear` | `(x,)` | `params: (w[, b])` | — | `(*x[:-1], w[0])`; saves `x` | `dx`, `dw` [, `db`] |
| `matmul` / `bmm` | `(a, b)` | — | `transpose_a`, `transpose_b` | broadcast matmul shape; saves `a, b` | `da`, `db` |
| `conv2d` | `(x,)` | `params: (w[, b])` | `stride, padding, dilation, groups` | `(N, C_out, H_out, W_out)`; saves `x` | `dx`, `dw` [, `db`] |
| `conv1d` | `(x,)` | `params: (w[, b])` | `stride, padding, dilation, groups, slice_len` | `(N, C_out, L_out)`; saves `x` | `dx`, `dw` [, `db`] |
| `batch_norm2d` | `(x,)` | `params: (w, b)`, `buffers: (rm, rv, nbt)` | — | `out, save_mean(fp32), save_invstd(fp32)`; saves `x, mean, invstd` | `dx`, `dw`, `db` |
| `max_pool2d` | `(x,)` | — | `kernel_size, stride, padding` | `out, indices(int64)`; saves `x, indices` | `dx` |
| `adaptive_avg_pool2d` | `(x,)` | — | `output_size` | `(N, C, oh, ow)`; saves `x` | `dx` |
| `view`/`reshape`/`flatten`/`transpose`/`permute`/`slice` | `(x,)` | — | shape/dim attrs | **0-byte** metadata view reusing `x` | **0-byte** grad alias |
| `expand` | `(x,)` | — | `shape`, use `-1` to keep an existing dimension | broadcasts size-one axes with shared storage | sums broadcast gradients back to input shape |
| `contiguous` / `cat` | `(x,)` / `(a, b, ...)` | — | `dim` (for `cat`) | allocates materialized shape | splits/copies `dx` |
| `repeat_kv` | `(x,)` | — | `num_heads, num_kv_heads` | 0-byte noop if `num_heads == num_kv_heads`, else expands `kv` | contracts `d_kv` |
| `rmsnorm` | `(x,)` | `params: (w,)` | `upcast_dtype` (`"fp32"` or `null`) | If `"fp32"` & `x != fp32`: `x_fp32`, `rstd`, temp `norm_fp32`, `norm_cast`, `out` (saves `x_fp32, rstd, norm_cast`). Else `out, rstd`. | If `"fp32"`: `d_norm_fp32`, `d_x_fp32`, `dw`, `dx`. Else `dw, dx`. |
| `layer_norm` | `(x,)` | `params: (w[, b])` | — | `out, mean(fp32), rstd(fp32)` | `dx`, `dw` [, `db`] |
| `relu` | `(x,)` | — | `inplace` (`bool`) | 0-byte alias if `inplace`, else `x.shape` | `dx` |
| `silu` / `gelu` | `(x,)` | — | — | `out`; saves `x` | `dx` |
| `silu_mul` | `(gate, up)` | — | — | `silu_gate`, `out`; saves `gate, silu_gate, up` | `d_gate`, `d_up` |
| `add` | `(a, b)` | — | `inplace` (`bool`) | 0-byte alias if `inplace`, else `a.shape` | routes `d_out` to `a` & `b` |
| `cast` | `(x,)` | — | `dtype` (`"bf16"`, `"fp32"`, `"compute"`) | 0-byte noop if same dtype, else target dtype | casts back to `x.dtype` |
| `softmax` | `(x,)` | — | `upcast_dtype` (default `"fp32"`) | `probs` in `upcast_dtype`; saves `probs` | `softmax.backward` (`d_scores` in `probs.dtype`) |
| `flash_attention` | `(q, k, v)` | — | `num_heads` | `softmax_lse(fp32)` + `out`; saves `q, k, v, out, lse` | `dq`, `dk`, `dv` |
| `cross_entropy` | `(logits, labels)` | — | `upcast_dtype`, `release_logits_before_backward` (`bool`) | `logits.float` -> `log_softmax` -> `nll_loss`; optional `del logits` right after forward | `nll_loss.bwd` -> `log_softmax.bwd` -> `cast.bwd` |
| `chunked_cross_entropy` | `(hidden, labels)` | `params: (lm_head_w,)` | `tile_tokens`, `dual_dw_buffer` | `cce.loss` + `cce.tile` | `head.dx`, tile bufs, `lm_head.dw` (+ `dw_accumulator` if `dual_dw_buffer`) |
| `square_mean_loss` | `(x,)` | — | — | `loss_buf` (`x.shape`) | `loss.backward` |
| `grouped_matmul` | `(x,)` | `params: (exp_w,)` | `top_k, out_dim, transpose_weight_in_backward` | `(tokens*top_k, out_dim)` | `dx`, `dw`, optional `gmm_transpose` workspace (only if source uses transposed workspace) |
| `ep_all_to_all` | `(x,)` | — | `direction` | `comm_buffer` if `ep_size > 1` else 0B | `comm_buffer` if `ep_size > 1` |

> **OpNode Early-Release Field**: Any `OpNode` also accepts top-level `"release_inputs_after_forward": ["logits"]` to explicitly release an input tensor immediately after forward (for example releasing `logits` right after `cross_entropy` when the trainer script calls `del logits` or drops references before `loss.backward()`).

---

## 4. Handling Novel / Non-Standard Kernels with `custom_op`

Whenever `modeling_*.py` calls a kernel not in the standard list (e.g., Triton/AscendC fused kernels, SSM scan, sparse indexer), emit `"op": "custom_op"` with exact tensor declarations from source:

```json
{
  "id": "layer.0.my_kernel",
  "op": "custom_op",
  "inputs": ["layer.0.qkv"],
  "params": ["layers.0.custom.weight"],
  "attrs": {
    "outputs": [
      {"name": "layer.0.k_state", "shape": [1, 32, 128, 128], "dtype": "fp32", "category": "activation"},
      {"name": "layer.0.k_out", "shape": [2048, 4096], "dtype": "compute", "category": "activation"}
    ],
    "save_inputs": ["layer.0.qkv"],
    "save_outputs": ["layer.0.k_state"],
    "backward_temps": [
      {"name": "layer.0.k_dstate", "shape": [1, 32, 128, 128], "dtype": "fp32", "category": "activation"}
    ]
  },
  "outputs": ["layer.0.k_state", "layer.0.k_out"]
}
```

---

## 5. Compact Multi-Layer JSON (`dims` + `repeat` + `first_replace`)

1. Declare scalar integers once under `"dims": {"B": 1, "S": 2048, ...}` and write arithmetic expressions in shapes like `["B*S", "H"]` or `["2*I", "H"]`.
2. Use `repeat` on parameters, buffers or blocks. `{i}`, `{i-1}` and `{i+1}` refer to the current, previous and next index. For blocks only, `first_replace` replaces exact string values after formatting the first iteration.
3. For interleaved wraps, use one group as an item of the graph's `blocks` array. This skeleton omits operators; add the actual `ops` to each child. A group takes only `repeat` and a nonempty list of plain blocks, without nested repeats.

```json
{
  "repeat": {"count": 22, "first_replace": {"layer.-1.out": "emb.out"}},
  "blocks": [
    {"name": "attn.{i}", "wrap_unit": "attn.{i}", "inputs": ["layer.{i-1}.out"], "outputs": ["attn.{i}.out"]},
    {"name": "mlp.{i}", "wrap_unit": "mlp.{i}", "inputs": ["attn.{i}.out"], "outputs": ["layer.{i}.out"]}
  ]
}
```

Execution order is `attn.0`, `mlp.0`, `attn.1`, `mlp.1`, etc. Two independent `repeat` entries instead expand all attention blocks before any MLP blocks.

---

## 6. Red-Line Anti-Patterns (Forbidden)

1. **NEVER** reuse another model's shapes or guess missing config keys (e.g. guessing `num_experts`, `vis_tokens`, or `hc_proj_dim` without reading `config.json` / `modeling_*.py` / `.safetensors`).
2. **NEVER** skip `.float()` / `dtype=torch.float32` casts seen in `modeling_*.py` (`RMSNorm` in HuggingFace `Llama`/`Mistral`/`Qwen`/`GLM`/`DeepSeek` almost always upcasts `x.to(torch.float32)` inside `forward`, doubling or tripling saved norm activation bytes!).
3. **NEVER** invent snapshot-fitted scratch buffers (e.g. setting `transpose_weight_in_backward: true` when `experts_implementation="eager"` is used, or `dual_dw_buffer: true` without verifying the loss kernel allocates a separate gradient accumulator).
