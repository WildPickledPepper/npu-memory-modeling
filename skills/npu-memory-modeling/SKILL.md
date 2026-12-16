---
name: npu-memory-modeling
description: >-
  Model-agnostic and framework-composable zero-calibration offline static ledger,
  source-driven computation graph IR, declarative RuntimeSpec framework composer,
  and per-device peak GPU/NPU training memory predictor. Use when the user asks to
  inspect open-source modeling_*.py / training scripts / safetensors headers offline,
  translate any model architecture or unseen training framework into declarative
  ModelGraphSpec + RuntimeSpec JSONs, predict per-card static base and peak allocated
  memory, or safely replay allocator snapshots.
---

# Source-Driven NPU / GPU Peak Memory Modeling (`mempred` v2.5)

This tool predicts per-device training or inference memory **completely offline** with **zero empirical coefficients, zero hardcoded model templates, zero closed framework enums, and zero GPU/NPU execution**.

Core formulation:

`Peak Allocated Bytes(t) = Resident Static Base (Y1..Y7) + Instantaneous In-Graph & Off-Graph Dynamic Storage(t)`

## Core Principle: Composable On BOTH Model Side and Framework Side

Never assume the tool already has a hard-coded template for your model OR your distributed trainer:

1. **Model Side (100% Source-Driven via `ModelGraphSpec`)**:
   - Read `config.json`, `modeling_*.py`, and `.safetensors` headers offline; construct a `ModelGraphSpec` JSON from 25 PyTorch ATen primitives + `custom_op` (never guess hidden fallback sizes).
2. **Framework Side (Open-Ended Composable `RuntimeSpec`, Presets Optional)**:
   - Common presets (`pytorch_2.10_fsdp2`, `pytorch_2.x_single`, `pytorch_2.x_ddp`, `deepspeed_zero1/2/3`) are simply saved `RuntimeSpec` configurations.
   - When you encounter **any unseen framework, newer library version, or custom parallel script** (e.g., `FSDP1`, `HuggingFace Accelerate`, `Megatron-LM / MindSpeed-LLM`, partial FFN-only TP, custom bucketed overlap), read the trainer source and compose a `"framework_profile": "custom[:name]"` + `RuntimeSpec` JSON using `ShardingRule`, `ResidentBufferSpec`, `CustomRuntimeHook`, and lifecycle flags — **without modifying `mempred` Python source code**.

## 6-Step Agent Workflow

### Step 1: Confirm Metric Scope & Prediction Fields
- Target metric: per-rank logical device `allocated` bytes (`metric_scope = "logical_device_allocated_bytes"`).
- Allocator `reserved` caching/fragmentation is **never fitted empirically**; only the physical lower bound `reserved >= peak_allocated` (`reserved_lower_bound`) is emitted, with fragmentation noted in `unknown_items`.
- Read [Schema & Field Reference](./references/schema_and_fields.md) for the exact `ModelGraphSpec`, `RuntimeSpec`, and output contracts.

### Step 2: Inspect Open-Source Model, Training Script & Optional Safetensors Offline
Extract AST facts without importing or executing untrusted Python code:

```bash
python ./scripts/predict_memory.py inspect-source \
  --model-source <path/to/modeling_*.py> \
  [--train-script <path/to/train.py>]

# Optional: extract exact tensor manifest skeleton from local safetensors headers (reads 8B + JSON header only)
python ./scripts/predict_memory.py extract-safetensors \
  --weights-dir <path/to/weights> \
  [--out manifest.json]
```

### Step 3: Build a Source-Derived `ModelGraph` JSON (or `ModelGraphBuilder`)
Read `config.json`, `modeling_*.py`, and backend kernel notes line by line to build a `ModelGraph` JSON:
- Follow [Source-to-Graph Guide](./references/source_to_graph_guide.md) for mapping `__init__` -> `manifest.parameters` / `manifest.buffers` and `forward()` -> `blocks` / `ops`.
- Use `repeat` + `dims` to keep multi-layer graphs compact, and use `custom_op` for any non-standard operator whose exact tensor shapes/dtypes are observed in source.
- Backend kernel note: standard PyTorch `embedding` computes `dw` in `compute_dtype`; if source/kernel verification shows a backend kernel (e.g. `torch_npu` ACLNN `embedding_dense_backward` in BF16 for certain shapes) allocates an extra FP32 gradient accumulator workspace, declare it explicitly on the op node via `"attrs": {"backward_accum_dtype": "fp32"}` — never silently guess it.
- If local `.safetensors` exist, verify your manifest element-for-element and shape-for-shape:

```bash
python ./scripts/predict_memory.py verify-manifest \
  --model-graph <model_graph.json> \
  --weights-dir <path/to/weights>
```

### Step 4: Audit Trainer Source & Compose `TrainingPlan` + `RuntimeSpec`
If the trainer or wrapper source is missing, name the fallback and its assumptions in `ModelGraphSpec.unknown_items`, e.g. `"FSDPTurbo source unavailable; using pytorch_2.10_fsdp2 as a baseline. Prefetch defaults and shard retention unverified."` Do not infer a runtime contract from a framework name or a matching peak.

Answer these **6 Framework Source Audit Questions** by reading the training script and framework code, then compose a `TrainingPlan` (+ inline `runtime_spec` or standalone `--runtime-spec <spec.json>`):

1. **Per-Tensor Sharding Scope**: Are `weight`, `grad`, `optimizer` globally sharded, partially TP-sharded (e.g. FFN-only via `tp_default_all_params=false` + `tp_rules`), or independently sharded (`param_shard_mode`, `grad_shard_mode`, `opt_shard_mode`, `ep_size`)?
2. **Resident Static State (`Y1..Y7`)**: Which gradient buffers persist across steps even if `zero_grad(set_to_none=True)` is called (`persistent_grad_buffer`: DDP Reducer buckets, FSDP1 `FlatParameter`, ZeRO-3 partitioned grads, Megatron `main_grad`)? Are there fixed communication buckets (`resident_buffers` like DeepSpeed `reduce_bucket_size * 2`)?
3. **Separate Autograd `.grad` Copy**: Does DDP/Accelerate allocate a separate `param.grad` alongside persistent buckets (`gradient_as_bucket_view=False` -> `separate_param_grad_copy=true`)?
4. **Forward / Backward Collectives Retention**: How many distinct wrap units are prefetched in each direction (`fwd_prefetch`, `bwd_prefetch`)? When are `all_gather` buffers freed? Are `reduce_scatter` outputs retained until the root callback (`defer_dp_allreduce_to_root`), even with one replica?
5. **Optimizer Scratch Allocation Mode**: How does `optimizer.step()` allocate temporaries (`foreach_1x` for PyTorch foreach AdamW, `single_per_param`, `flat_single_2x_plus_fp32_grad` for DeepSpeed ZeRO flattened sub-groups, or `fused_0x`)?
6. **Pipeline Schedule, Gradient Accumulation & Custom Hooks**:
   - Does `gradient_accumulation` sync on every microbatch (PyTorch FSDP2 default `grad_sync_mode="every_microbatch"`, draining `pending_rs` at each microbatch's `_root_post_backward_final_callback` while keeping accumulated `.grad` shards) or defer HSDP sync via `no_sync` (`grad_sync_mode="last_microbatch"`)?
   - Does PP use `1f1b` or `fill_drain` (`pp_stage_groups` + `pp_stage` per rank)? Does the unseen framework allocate extra stage/step hooks expressible via `custom_hooks`?

Check ALL `TrainingPlan` field names, exact defaults, and graph-vs-plan boundary rules in [Schema & Field Reference](./references/schema_and_fields.md), and concrete trainer recipes (`PyTorch FSDP1`, `HuggingFace Accelerate`, `Partial TP`, `DeepSpeed ZeRO-1/2/3`, `MindSpeed/Megatron DistOpt`) in [Framework Profiles & RuntimeSpec Guide](./references/framework_profiles.md) and [custom_runtime_spec_example.json](./examples/custom_runtime_spec_example.json). Keep `base_runtime_bytes = 0` unless explicitly known.

### Step 5: Compute Static Ledger, Run Timeline Sweep & Seal Artifacts
`static --compact` keeps the summary and totals but omits `entries` and `group_bytes`. Omit this flag to audit individual storage entries.

```bash
python ./scripts/predict_memory.py static \
  --model-graph <model_graph.json> \
  --plan <plan.json> \
  [--runtime-spec <runtime_spec.json>] \
  [--compact]

python ./scripts/predict_memory.py predict \
  --model-graph <model_graph.json> \
  --plan <plan.json> \
  [--runtime-spec <runtime_spec.json>] \
  [--weights-dir <path/to/weights>] \
  --out <output_dir>
```

Check `<output_dir>`:
1. `prediction_summary.json` — static ledger (`Y1..Y7` + CPU), cold/steady peaks, phase peaks, live blocks, `framework_profile` (with resolved `runtime_spec`), `reserved_lower_bound`, and `unknown_items`.
2. `event_table.csv` & `event_table.md` — full timeline sorted strictly by `event_id` (`in_graph` vs `off_graph`).
3. `curve_report.html` — standalone HTML/SVG memory curve.
4. `seal.json` — SHA-256 hashes of every artifact and engine source file (`mempred-seal-v2`). **Seal before running hardware.**

### Step 6: Optional Post-Run Snapshot Replay & Cross-Architecture Benchmarks
```bash
python ./scripts/predict_memory.py replay-snapshot <snapshot.pickle> [--device 0] [--release free_requested]
python ./scripts/predict_memory.py benchmark-heldout --out outputs/heldout-dense-benchmark
python ./scripts/predict_memory.py benchmark-public --out outputs/public-benchmarks
```

- Browse runnable multi-architecture & custom-framework examples (`qwen25_0.5b_graph.json`, `deepseek_mla_moe_4l_graph.json`, `resnet50_graph.json`, `custom_runtime_spec_example.json`) in [run_examples.sh](./examples/run_examples.sh) and verified zero-empirical results in [Validation Matrix](./references/validation_matrix.md).

## Strict Guardrails
- **Never hardcode model shapes or unseen framework hacks**: if an architecture detail, distributed collective, or backend kernel workspace is unknown from source/config, record it explicitly in `unknown_items` (or compose a declarative `ModelGraphSpec`/`RuntimeSpec` JSON once verified in source).
- **Never add empirical constants or multipliers**: do not fit `reserved` ratios, measured runtime residuals (`base_runtime_bytes`), or snapshot-tuned multipliers.
- **Any discrepancy found via `replay-snapshot`** must be traced back to the exact model source line or framework/kernel mechanism — never patched with ad-hoc per-case workarounds.
- **Keep private data out of deliverables**: strip host IPs, usernames, credentials, and private paths.
