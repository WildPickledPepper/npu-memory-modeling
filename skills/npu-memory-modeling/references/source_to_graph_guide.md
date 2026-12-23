# Source-to-Graph Guide: Building `ModelGraph` from Any Open-Source Code

Instead of hardcoding model templates in Python, `mempred` v2 lets you inspect **any** architecture's actual `config.json`, `modeling_*.py`, and training script and emit a model-agnostic `ModelGraphSpec` JSON (or `ModelGraphBuilder` script).

---

## Batch protocol

Start with one indexed evidence root, a new writable directory and a JSON manifest. Keep original source, hand-written decisions and sealed output separate. Use a fresh batch for another independent blind run. Use one writer for a batch. The same command takes either one case or many. IDs must be unique and contain only letters, digits, underscores and hyphens. Repeat the exact manifest and root when resuming.

```json
{
  "defaults": {
    "plan": "plan.json",
    "extract": {"config": "resolved.json", "trainer": "train.py", "sources": ["parallel.py"]}
  },
  "cases": [
    {"id": "base", "source": {"model_source": "model.py", "signature": "signature.json"}},
    {"id": "small", "source": {"model_source": "model.py", "signature": "signature.json"},
     "options": {"micro_batch": 1}}
  ]
}
```

Case fields replace the corresponding default field as a whole. File references are relative to the evidence root. `plan`, `signature`, `options`, `facts` and `graph` also accept inline objects. Choose `extract` (arguments for `extract-facts` in Python snake case, including any `env_profiles`, `case_index`, `case_id`, `input_manifest`) or a verified `facts` report. Choose `source` or a supplied unbound `graph`. `source` also accepts `model_config`, `config_section`, `base_model_config`, `config_source`, `trainer` and `module_sources`. Supply `framework_spec` as a relative file when needed. Use distinct cases for distinct ranks. Preserve the requested workload and rank in the plan.

1. Run `review-batch --manifest JOBS.json --evidence-root INPUT --out WORK` with the prediction CLI. Read `WORK/review.md` first. Each case in `queue.json` gives the selected plan fields, source sites, locked facts and pointers into `evidence.json`. `questions` links each decision ID to the exact affected cases and stage. For a question's topic, look up the file IDs in the case's `hints`, then the file path, digest and numbered excerpts in the catalog. These are bounded suggestions. Read the actual definitions, callers and guards before citing. Inspect case files in `cases/<id>/`, including `facts.json`, `draft.json`, `graph.json`, `plan.json` and `base.json`.
2. If needed, submit `{"queue":"<digest>","revisions":{"base":{"edits":[...],"plan":{"bwd_prefetch":null}}}}`. Use the [local edit format](#agent-review) without the outer patch hash. Alternatively supply `graph` as a full revised graph object instead of `edits`. Each case revision is a replacement relative to the original draft. Include all edits you wish to keep. Revision changes reopen affected questions. Original shape, inputs, rank and workload coordinates must not be altered. Use a new manifest for another workload.
3. Use `answers-template.json` as a starting point. Write a separate JSON file for each reply. Supply the current `queue` digest and an `answers` object keyed by the provided question IDs. Omit unfinished questions or leave their status `pending`. For example, a direct code definition decision might be `{"status":"checked","basis":"direct","impact":"none","note":"The block calls the local gate before the output projection.","sources":["model.py:83"]}`. Confirm all targets of a shared question. `reopen` takes an array of active answered IDs for reconsideration on unsealed cases. Never overwrite reused answers with a blanket decision.
4. `checked` or `inactive` requires direct or derived evidence and `impact="none"` for the claim. For `basis="derived"` include a specific `derivation`. For `unresolved`, choose `basis` from `assumption`, `missing`, `partial` and `impact` from `bounded`, `unknown`, `material`. Give `bound` and its derivation for a bounded effect. A known significant mismatch is material and prevents primary export. Retain missing evidence even if the automatic graph happens to give a plausible peak. The existing per-check fields below still apply. A schedule override requires a cited explicit selection, not just `train_step`. For `conditional/image` only confirm the conditional fallback scenario when warranted, give `scenario="conditional_fallback"` and cite the exact image construction. To predict an observed image grid, regenerate with that input. Always label the assumption.
5. Submit with `--responses DECISIONS.json --seal`. Read the new queue. The tool checks the actual graph and plan even with empty options. For `candidate`, inspect `effective.json` and `candidate.json` and repeat with the current IDs. Do not manually reapply options. A `ready` case can be sealed by adding `--seal` without sending the answers again. `--diagnostic` finalizes only blocked cases for diagnosis. A finalized bundle is immutable. `error` and invalid answers require correction. After a source, manifest or engine change, start a new directory. Do not change generated files.
6. Review every final bundle, remaining assumptions and audit status. The primary path runs the main timeline without extra sensitivity simulations. When needed, use the bound graph and the same options in the standalone commands for sensitivity analysis. `timing.json` reports per-invocation preparation, review, candidate, prediction and export times. Gaps between invocations include user or agent work, queueing and idle time.

## Agent review

Use `extract-graph --training` for training drafts. For inference, omit the loss. Index model code and the trainer in `extract-facts` and supply `--env-profiles` when the configuration names a profile. Use a fresh working directory outside the Skill.

```bash
python scripts/predict_memory.py review-graph --model-graph draft.json --plan plan.json --facts facts.json --evidence-root INPUT --out checklist.json
```

The agent reads source and repairs a separate working copy. Check every `sites` entry, including the members of repeated groups. Trace actual shapes, precision, storage ownership, saved activations and release points, plus missed operations outside the checklist. Keep unsupported branches in `unknown_items`. Never tune a graph to a measurement. If extraction was rejected, build a graph from the underlying source and use it as the first draft.

Compare the entire entry with the graph even if the signature selects a submodule. For `missing_wrapper/` items, check the input producer, branch guard, wrapper registrations and any prefetch that survives the branch. Restore active modules before regenerating the worksheet. For a remaining gap use `inactive` only with evidence that this workload bypasses the module, or `unresolved` when activity is unknown. A general `checked` decision cannot clear a missing module. Include the launcher configuration in the indexed sources when it changes the active path.

```bash
python scripts/predict_memory.py review-graph --draft draft.json --draft-plan original-plan.json --model-graph revised.json --plan plan.json --facts facts.json --evidence-root INPUT --out final-checks.json
python scripts/predict_memory.py review-graph --draft draft.json --draft-plan original-plan.json --model-graph revised.json --plan plan.json --facts facts.json --evidence-root INPUT --decisions final-checks.json --out reviewed.json
```

Omit `--draft-plan` in both commands if the plan was unchanged. Inspect `changes` and `plan_changes` before filling decisions. For an `override/` cite the active implementation, including the actual guard or setter. Distinguish an absent setter from an explicit empty list. For `conflict/` inspect the cited execution order and fix the discrepancy. A remaining conflict must be marked `unresolved`. Correct structural errors such as missing producers before review. Inspect all `unknown_items` even after a successful binding.

Between the commands, fill only `decisions` in `final-checks.json`. For each item set `status` to `checked` or `unresolved`, give a specific `note` and cite `sources` as a list of indexed relative paths with one-based lines, e.g. `["model.py:28"]`. Explain each change from the original draft. Cite the nearest known caller when the callee is unavailable and explain the missing information. A source-line check establishes traceability only. Use `reviewed.json` with the same plan and facts, `--require-graph-review` and the normal framework checks. Inspect `framework_profile.audit.graph_review` and `unknown_items`. Keep draft, revisions, evidence and sealed prediction together. A changed candidate needs review of the affected paths before recommendation.

### Sealing and candidate review

- `missing_wrapper/` covers individual repeated owners. `missing_parameter/` also covers unused device parameters without a registration. Supply implementation evidence for `inactive`. Restore active calls in the graph. Unresolved missing sites, conflicting order or defaults, revisions, plan overrides, replacement storage or prefetch scope block a formal seal. Other unknowns remain visible. Use `--quick` while investigating.
- For a `replacement/` decision, describe `saved`, `temporaries` and `workspace` in separate nonempty strings alongside `note` and `sources`. Cite the implementation and account for allocations removed by the change. If internal storage is unknown, leave it unresolved. Modify graph attributes to model storage. Explanatory text alone cannot allocate tensors.
- For a global forward or backward prefetch override include `"scope":"global"` and a `registration_order` explanation with the setter and wrapper construction order. For a local FSDP2 disable keep `bwd_prefetch` null and set `disable_implicit_prefetch_units` to exact owner names. Check the owner issuing the request, which can differ from the target being fetched. Explicit target lists remain separate.
- For `implementation`, cite only indexed model implementation files and describe definitions and guard locations independent of the workload. Check the active branches, tensor shapes and storage separately for each configuration. Reuse only a previously checked inventory for matching source hashes within the same authorized batch.

For changed options, prepare a single rank and use the same plan, facts, hardware, batch, options and framework program in all three calls. Start a new base review for a different framework. The first command produces a `binding` and a `worksheet`. Fill only `worksheet.decisions`. The bound candidate retains the symbolic base graph and must receive the same options once.

```bash
python scripts/predict_memory.py review-graph --model-graph reviewed.json --plan plan.json --facts facts.json --evidence-root INPUT --options options.json --out candidate-checks.json
python scripts/predict_memory.py review-graph --model-graph reviewed.json --plan plan.json --facts facts.json --evidence-root INPUT --options options.json --decisions candidate-checks.json --out checked-candidate.json
python scripts/predict_memory.py predict --model-graph checked-candidate.json --require-graph-review --plan plan.json --facts facts.json --evidence-root INPUT --options options.json --peak-only --out prediction
```

### Local edits and reuse

Run `python scripts/predict_memory.py patch-graph --model-graph draft.json --patch edits.json --out revised.json`. Use the exact `graph_sha256` from the draft checklist. This example assumes a repeated operator in two blocks.

```json
{
  "graph_sha256": "<draft digest>",
  "edits": [
    {"op_id": "block.{i}.gate", "expect_op": "custom_op", "count": 2,
     "attrs": {"save_inputs": ["block.{i}.hidden"]}}
  ]
}
```

`attrs` merges named attributes. Use `replace` with an array of operations to expand a node. The optional `{i}` matches one numeric index and `count` defaults to one. Other edits include `{"move_block":"lookup","before":"encoder"}`, `{"block":"encoder","inputs":["features"]}`, `insert_block` with a complete block and `before`, `add_parameters` and `add_buffers`. Edits are applied in order to a copy. Check tensor dependencies, active branches, symbolic dimensions and storage after changes. Keep the original graph and rebind the revised one.

For repeated workloads, supply `--reuse-review previously-reviewed.json` only when generating a worksheet. Keep previous graphs outside the Skill. Inspect `reused_from` and review all pending decisions. Do not transfer answers across independent blind trials. In Python, process related inputs in one process to reuse bounded caches of parsed source, preset call traversal and symbolic graphs. Recheck branch-specific conditions and input hashes. Changes in code, shapes or training assumptions can invalidate earlier judgments.

## 1. Inspecting Source Offline (`inspect-source`)

For ordinary modules the static reader can inline same-file undecorated helper functions, local methods, static guards, bounded `range` loops and input `split` or `chunk` loops. Preserve the real operation (`view`, `reshape`, `contiguous` or `clone`). The simulator uses element strides and offsets to distinguish views from allocations. Different input extents can change loop counts. Regenerate the graph if a split dimension changes. Dynamic control flow, unsupported mutations and ambiguous sources require review.

For a chunked training loss, inspect the caller, actual kernel, backward and launch configuration together. Index the selected implementation and trainer YAML through `--source`. Check the feature switch, vocabulary versus token axis, number of rotating slots, wait dependencies, tail allocation, `store_logits`, effective label count and gradient scaling. Check `audit.tile_schedule` and review the materialized candidate with the same options (an empty JSON object when no override is requested). A positive `loss_tile_tokens` explicitly selects the token alternative. Omit that key to use the indexed trainer's schedule. Never translate a vocabulary tile size into a token tile size. If the implementation changes or additional nesting is active, resolve the schedule again. Do not count full iterations as independent live allocations.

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

Inspect `decoder_forward_sites`, all parameter owners and the separate attention and feed-forward paths. The reader recognizes structural patterns and does not execute target code. It assumes no KV cache. Check nested rotary configuration, query and key layout, out-of-place scaling, mask and packing temporaries. Verify that the sparse indexer emits token indices or a block mask and check any padded tail. Aggregated `custom_op` nodes for routing, gated delta, indexers, hyper-connections or grouped attention require review of their saved tensors and backward scratch. For a rejected or ambiguous path, obtain the missing implementation before declaring coverage.

For multimodal training, pass `--facts` and `--evidence-root` when creating the graph. Trace the actual collator registration, template, processor, text-only flag, image token and batch media. An empty-media fallback can still execute the vision tower. `conditional/image` requires checking these guards against the workload, explicitly labeling a conditional scenario and citing implementation lines. Keep it unresolved if the scenario cannot be established. For one known image per local batch, supply `image_grid_thw` as three positive patch-grid counts after preprocessing. Check the patch projection, block owners, post-merge token count and placeholder scatter. Multiple images, video, extra feature taps and alternate encoders need separate modeling. Never transfer a fallback grid to real media without evidence.

For ordinary modules, pass each local helper file with `--module-source` and index it in the evidence. Check the imported symbol, aliases, active branch and each `shape_guard`. Regenerate after a guarded extent changes. Data-dependent branches and unsupported Python require source review. For each `autograd/` check, compare `Function.apply` with the two primitive lists, `save_for_backward` storage identities and the ordered gradient returns including `None`. Unresolved custom backward programs block formal export.

For decoder graphs verify the selected `qhc_implementation`, `rmsnorm_implementation` and `qhc_residual_injection` against effective configuration before using them in a signature. Check grouped normalization, the injection gate retained across the sublayer, and final reduction. Check routing precision, top-k indices, balance, permutation, shared expert order, per-expert versus grouped execution and fused weighting. Check the packed low-rank key/value views and the single-head rotary broadcast. Never add an aggregate estimate for storage already represented by these nodes. Inspect the effective candidate even with empty options. A source-derived tiled loss can replace the head and loss automatically. Verify its actual axis, slots, tail, and waits without supplying a guessed token tile.

For `delta_scan` confirm the no-cache training branch, grouped causal convolution, selected activation, chunk size, padding and the two unit-triangular solves. Trace any hub decorator or operator replacement. The eager estimate is conditional when the runtime dispatch is unknown. Check saved input states in reverse chunk order and distinguish the final discarded state. Internal backward scratch still requires review. For `index_select_tokens` confirm the no-grad decorator, compressed versus per-token keys, fp32 scoring, reduction, selection dtype and mask construction. Check real sequence packing and cached prefix handling before accepting the dense candidate count.

For `token_history` check the n-gram index offsets and backing storage, the exact host vocabulary owner and local rows, any prefetch, and sparse gradient staging. For `table_routing` verify the configured layer types and token-to-expert table. For `grouped_attention` confirm which layers actually use compression, the sink column, the shared key/value layout and grouped projection. For `stream_mixing` check the number of normalization iterations and the retained mixing tensors. Confirm that checkpoint offload releases only storage exclusively owned by that checkpoint. Shared views and IDs held by embedding backward must survive. Keep these checks even when no `custom_op` remains.

Preserve the source digest, `decoder_settings`, `decoder_forward_sites` and every `shape_guard` when editing a draft. Regenerate when indexed training settings change or were missing at extraction. Verify the resulting graph and plan after framework and storage rules have run, including empty-option runs. Reopen changed saved tensors, releases, input lifetimes, stage placement and internal execution order. An old receipt cannot attest to a different materialized candidate. Check nonconstant guards against the actual input even if all literal dead branches have been discarded.

Try `extract-graph --model-source model.py --model-config config.json --signature signature.json --out graph.json` first. The signature supplies the entry class, weight dtype and named input shapes and dtypes. For direct `predict --model-source`, also specify the external training loss in the signature. Check the emitted parameter names, folded guards and helper calls in manifest notes.

The reader follows same-file submodules, fixed module lists and tensor helpers within one wrap unit. Supported forward expressions include typed casts, per-feature weights, square, last-axis mean with a retained dimension, reciprocal square root, scalar arithmetic, multiplication, views, transposes, batched matmul, softmax and out-of-place dropout. A model can read view dimensions from an earlier tensor's shape. Check each reshape after a transpose. Strided copies are assumptions. Verify separate wrapping, custom autograd, dynamic routing, native kernels and patched implementations independently.

For FSDP2, check which parameters remain outside the child registrations. A tied embedding and head may belong to a single parent `fsdp_root_unit`. Verify the parent call independently. On the PyTorch 2.10 preset, automatic `fsdp_root_reshard_after_forward` retains the full parent through backward. Explicit true releases it after the last model block and gathers it again on backward entry. Keep an external loss outside that boundary. Confirm the owner and call sites in the effective plan and execution rules. Separate parameter ownership from the lifetime of collective buffers.

For `--sequence-parallel`, check the locked `sequence_parallel` flag, tensor and context group sizes, token divisibility, vocabulary embedding and column/row projection axes. Verify residual length `S / (CP * TP)`, column gather to `S / CP`, saved input shard, backward regather, and row reduce-scatter. The dense preset assumes a shared gather buffer per dtype and vocabulary embedding reduce-scatter. Verify different embedding paths, custom kernels or expert dispatch separately.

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
