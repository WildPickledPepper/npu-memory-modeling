# Composable `RuntimeSpec` & Open-Source Framework Profiles

While `ModelGraphSpec` captures any model architecture from `config.json` and `modeling_*.py`, `RuntimeSpec` (`src/mempred/runtime_spec.py`) lets an Agent compose **any** distributed training framework, custom trainer script, or library version declaratively in JSON — using physical primitives instead of a closed enum.

---

## 1. Built-in Framework Presets (Saved `RuntimeSpec` Configurations)

`TrainingPlan.framework_profile` accepts either a built-in preset ID below **or** `"custom"` / `"custom:<name>"` paired with `TrainingPlan.runtime_spec` (or CLI `--runtime-spec <file.json>`).

| `profile_id` | Open-Source Basis | Exact Default `RuntimeSpec` Primitives |
|---|---|---|
| `pytorch_2.10_fsdp2` | `torch/distributed/fsdp/_fully_shard/_fsdp_param_group.py`, `_fsdp_collectives.py` | `persistent_grad_buffer=false`, `keep_comm_buffer_on_noreshard=false`, `defer_dp_allreduce_to_root=null` (auto-True for HSDP `dp_replicas > 1` on both pure-NPU and CPU offload). |
| `pytorch_2.x_single` | `torch/autograd/graph.py`, `torch/optim/adamw.py` | Single-card eager execution (`persistent_grad_buffer=null` -> obeys `zero_grad_set_to_none`); `foreach_1x` per-param `_foreach_sqrt` temps. |
| `pytorch_2.x_ddp` | `torch/nn/parallel/distributed.py`, `c10d/reducer.cpp` | `persistent_grad_buffer=true`, `separate_param_grad_copy=false` (matches default `DDP(gradient_as_bucket_view=True)`). |
| `deepspeed_zero1` | `deepspeed/runtime/zero/stage_1_and_2.py` | `opt_shard` via `sharding_strategy="zero1"`, `persistent_grad_buffer=false`, `optimizer_temp_mode="flat_single_2x_plus_fp32_grad"`. |
| `deepspeed_zero2` | `deepspeed/runtime/zero/stage_1_and_2.py` | `grad+opt` sharded via `sharding_strategy="zero2"`, `persistent_grad_buffer=false`, `optimizer_temp_mode="flat_single_2x_plus_fp32_grad"`. |
| `deepspeed_zero3` | `deepspeed/runtime/zero/partition_parameters.py`, `stage3.py` | `weight+grad+opt` sharded, `persistent_grad_buffer=true`, `optimizer_temp_mode="flat_single_2x_plus_fp32_grad"` (declare `reduce_bucket_size * 2` in `resident_buffers`). |

---

## 2. How to Compose `RuntimeSpec` for Unseen Frameworks & Custom Scripts

When encountering a framework not in the table above (e.g., **PyTorch FSDP1**, **HuggingFace Accelerate**, **Megatron-LM / MindSpeed-LLM**, **Partial FFN-Only TP**, or a custom internal runtime), inspect the trainer's source code and answer the 6 questions below to build a `RuntimeSpec` JSON:

### Q1. Which tensors are sharded (`weight` / `grad` / `opt` / partial `TP`)?
- Global sharding overrides: `param_shard_mode`, `grad_shard_mode`, `opt_shard_mode` (`"auto" | "replicated" | "fsdp"`).
- Partial Tensor Parallelism: set `"tp_default_all_params": false` and add `tp_rules`:
  ```json
  "tp_default_all_params": false,
  "tp_rules": [
    {"pattern": "mlp", "match_field": "role", "tp_size": 4}
  ]
  ```

### Q2. Which gradient buffers or communication pools stay resident (`Y4` / `Y6`)?
- `persistent_grad_buffer: true` puts local gradient buffers into `Y4_grad_buffer` across steps even when `zero_grad(set_to_none=True)` runs (e.g. DDP Reducer buckets, FSDP1 `FlatParameter` sharded grad, DeepSpeed ZeRO-3 partitioned grad, Megatron FP32 `main_grad`).
- `resident_buffers`: declare fixed-size framework buffers from trainer config into `Y6_other_buffer`:
  ```json
  "resident_buffers": [
    {"name": "deepspeed.reduce_bucket", "nbytes": 64000000, "reason": "zero3_reduce_bucket_size"}
  ]
  ```

### Q3. Does autograd retain an extra `.grad` tensor copy (`separate_param_grad_copy`)?
- Set `"separate_param_grad_copy": true` when `DDP(gradient_as_bucket_view=False)` (default in **HuggingFace Accelerate**) holds standalone `param.grad` tensors (`accum_grads`, freed at `zero_grad`) alongside persistent `Reducer` buckets (`Y4`).

### Q4. How do `post_forward` & HSDP sync behave?
- `"keep_comm_buffer_on_noreshard": false` (PyTorch 2.10 FSDP2 default): even when `reshard_after_forward=false`, temporary `AllGather` comm buffers are released right after copy-out, retaining only unpacked weights.
- `{"defer_dp_allreduce_to_root": true}` holds `reduce_scatter` outputs until the root backward callback. With `dp_replicas=1` this models retention only: no replica AllReduce is emitted. Offloaded shards transfer to CPU at the callback. On device, FP32 reduction and BF16 gradients may coexist; matching dtypes can reuse the shard. With `null`, only multi-replica FSDP2/HSDP defers by default. This is separate from overlap of the full reduction input (`async_reduce_scatter_overlap`).

### Q5. How does the optimizer allocate temporary scratch (`optimizer_temp_mode`)?
- `"foreach_1x"`: PyTorch multi-tensor `_foreach_sqrt` (`1×` single moment tensor size across updated params).
- `"single_per_param"`: sequential per-parameter temp (bounded by largest updated parameter).
- `"flat_single_2x_plus_fp32_grad"`: DeepSpeed ZeRO flattened sub-group step (`_prepare_fp32_grad_for_sub_group` + single-tensor Adam `sqrt`/`denom`).
- `"fused_0x"`: fused kernel with zero separate multi-tensor optimizer scratch.

### Q6. Pipeline schedule & `custom_hooks` for framework-specific allocations
- `TrainingPlan.pp_schedule`: `"none" | "1f1b" | "fill_drain"` (GPipe all-forward-then-all-backward), paired with `pp_stage_groups` and `pp_stage`. Boundary P2P activation/grad tensors are automatically inferred across arbitrary stage cuts.
- `custom_hooks`: inject any framework-specific allocation evaluated from symbolic expressions (`total_param_bytes`, `total_opt_bytes`, `unit_compute_bytes`, `unit_shard_bytes`, `unit_reduce_bytes`, `unit_grad_bytes`):
  ```json
  "custom_hooks": [
    {
      "name": "stage_scratch",
      "phase": "post_backward",
      "module_pattern": "layer.*",
      "nbytes": "unit_shard_bytes // 2",
      "category": "workspace",
      "release_at": "post_backward"
    }
  ]
  ```

---

## 3. Ready-to-Use Composable Recipes (JSON)

| Scenario | Declarative `TrainingPlan` + `RuntimeSpec` Settings |
|---|---|
| **PyTorch FSDP1 (`FULL_SHARD`)** | `framework_profile="custom:fsdp1_full"`, `sharding_strategy="fsdp2"`, `reshard_after_forward=true`, `reduce_dtype="bf16"`, `runtime_spec={"param_shard_mode": "fsdp", "grad_shard_mode": "fsdp", "opt_shard_mode": "fsdp", "persistent_grad_buffer": true}` |
| **PyTorch FSDP1 (`SHARD_GRAD_OP`)** | Same as `FULL_SHARD` except `reshard_after_forward=false` (`param_shard_mode="fsdp"`, weights remain sharded at steady step base!) |
| **HuggingFace Accelerate (DDP)** | `framework_profile="custom:accelerate_ddp"`, `sharding_strategy="ddp"`, `runtime_spec={"persistent_grad_buffer": true, "separate_param_grad_copy": true}` |
| **Partial FFN-Only TP=4** | `tp_size=4`, `sharding_strategy="none"`, `runtime_spec={"tp_default_all_params": false, "tp_rules": [{"pattern": "mlp", "match_field": "role", "tp_size": 4}]}` |
| **Megatron / MindSpeed BF16 + DistOpt** | `framework_profile="custom:megatron_distopt"`, `fsdp_size=dp`, `tp_size=tp`, `grad_dtype="fp32"`, `master_dtype="fp32"`, `moment_dtype="fp32"`, `zero_grad_set_to_none=false`, `optimizer="adamw_fused"`, `runtime_spec={"param_shard_mode": "replicated", "grad_shard_mode": "replicated", "opt_shard_mode": "fsdp", "persistent_grad_buffer": true, "optimizer_temp_mode": "fused_0x"}` |

---

## 4. Non-Empirical Policy on Unknown Framework / Vendor State

- `base_runtime_bytes`, `init_workspace_bytes`, `op_workspace_bytes` default strictly to `0`.
- Persistent BLAS/CANN driver context workspaces and allocator caching-pool fragmentation (`reserved - allocated`) are never estimated with heuristic multipliers; `PredictionResult` reports `reserved_lower_bound.lower_bound_bytes = steady_peak.peak_bytes` and documents unmodeled items in `unknown_items`.
