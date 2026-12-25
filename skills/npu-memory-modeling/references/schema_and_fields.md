# Schema, `ModelGraphSpec` Format & Static Accounting Reference (`mempred-v2`)

## 1. Two-Stage Exact Decomposition

`mempred` strictly separates **Step 1 (Static Resident Base)** from **Step 2 (Instantaneous In-Graph + Off-Graph Peak)**:

- **Capacity Equation at Event $t$**: `allocated_bytes(t) = resident_bytes(t) + dynamic_bytes(t)`.
- **Conservation Invariants (`MemoryGraph.sweep`)**:
  - Every `StorageBlock` uses inclusive lifetime (`born_event` allocation happens before freeing `last_event` inputs).
  - Non-resident pinned blocks must be explicitly freed before step end; at sweep end `after_bytes == resident_steady_bytes`.
  - At `cold_peak` and `steady_peak`, `reconciled_live_bytes == sum(live_blocks) == peak_bytes` byte-for-byte.

## 2. `ModelGraphSpec` JSON Schema (`mempred-graph-v2`)

```json
{
  "schema_version": "mempred-graph-v2",
  "dims": {"B": 1, "S": 2048, "H": 896},
  "manifest": {
    "name": "my_model",
    "parameters": [
      {"name": "...", "module_group": "...", "shape": ["H", "H"], "dtype": "bf16", "role": "attn", "tp_axis": "col"}
    ],
    "buffers": [
      {"name": "...", "module_group": "...", "shape": [32], "dtype": "fp32", "persistent": true}
    ],
    "source_files": ["modeling_my_model.py"],
    "unknown_items": []
  },
  "inputs": [
    {"name": "input_ids", "shape": ["B", "S"], "dtype": "int64", "category": "input", "requires_grad": false, "pinned_for_step": false}
  ],
  "blocks": [
    {
      "name": "layer.{i}",
      "repeat": {"count": 4, "index_var": "i", "start": 0, "first_replace": {"layer.-1.out": "emb.out"}},
      "wrap_unit": "layer.{i}",
      "checkpoint": true,
      "inputs": ["layer.{i-1}.out"],
      "outputs": ["layer.{i}.out"],
      "ops": [ ... ]
    }
  ],
  "unknown_items": []
}
```

## 3. Step-1 Static Resident Ledger (`Y1..Y7` + CPU)

Computed per rank in `src/mempred/static_model.py`:

| Field | Name | Placement Rule |
|---|---|---|
| `y1_weight_bytes` | $Y_1$ Weights | Un-offloaded local parameter shards (`chunk_dim0_numel` along dim 0, tied weights deduplicated). `0` when `cpu_offload_params=true`. |
| `y2_master_bytes` | $Y_2$ FP32 Master | Independent FP32 master shards when `master_dtype="fp32"` and `weight_dtype != "fp32"`. |
| `y3_optimizer_bytes` | $Y_3$ Optimizer State | Cold init = `0`; steady = AdamW `m,v` (`+max` if `amsgrad`) in `moment_dtype`, SGD momentum, or Adafactor factored tensors. |
| `y4_grad_buffer_bytes` | $Y_4$ Persistent Grad Buffer | Non-zero when `RuntimeSpec.persistent_grad_buffer=true` (e.g. DDP buckets, ZeRO-3 grads, Megatron `main_grad`), `zero_grad_set_to_none=false` when the framework retains gradients after the optimizer step, or bounded `resident_grad_budget_bytes`. |
| `y5_model_buffer_bytes` | $Y_5$ Model Buffers | Replicated persistent device buffers (e.g. RoPE `inv_freq`, BatchNorm stats). |
| `y6_other_buffer_bytes` | $Y_6$ Other Resident Buffers | Explicit runtime context (`base_runtime_bytes`, default `0`) plus declarative `RuntimeSpec.resident_buffers`. |
| `y7_padding_meta_bytes` | $Y_7$ Shard Padding & Quant Meta | Uneven dim-0 chunk tail padding + quantization group scales (`ceil(n/g) * scale_width`). |
| `resident_init_bytes` | $S_{\text{init}}$ | `Y1 + Y2 + Y4 + Y5 + Y6 + Y7` before lazy Step-1 optimizer allocation. |
| `resident_steady_bytes` | $S_k$ | `Y1..Y7` after Step-1 optimizer initialization. |
| `cpu_resident_bytes` | Host Resident | Host-only parameters + CPU-offloaded `weight`/`master`/`opt_state`. |

Joint interaction helper: `compute_interaction(manifest, p00, p10, p01, p11) = F11 - F10 - F01 + F00`.

## 4. `TrainingPlan` JSON Schema, Defaults & Graph-vs-Plan Split

`TrainingPlan.from_dict()` rejects unknown keys with `ValueError` (comment keys prefixed with `_`, such as `_note`, are ignored).

| Group | Fields & Exact Defaults (`allowed values`) |
|---|---|
| **Framework** | `framework_profile = "custom"` (no implicit dynamic schedule). Supply [FrameworkSpec](framework_program.md) or explicitly select a matching preset. `runtime_spec = null` |
| **Iteration** | `grad_accum_steps = 1` (`>0`), `grad_sync_mode = "every_microbatch"` (`every_microbatch \| last_microbatch`), `num_steps = 2` (`1`: cold init only; `>=2`: Step 1 creates optimizer states, Step 2 measures steady state), `inference_only = false` |
| **Topology** | `world_size = 1`, `fsdp_size = 1`, `tp_size = 1`, `pp_size = 1`, `pp_stage = 0`, `pp_schedule = "none"` (`none \| 1f1b \| fill_drain`), `pp_stage_groups = null`, `cp_size = 1`, `ep_size = 1`, `rank = 0`, `device_id = 0` |
| **Sharding** | `sharding_strategy = "fsdp2"` (`none \| ddp \| zero1 \| zero2 \| zero3 \| fsdp2 \| hsdp \| custom`), `wrap_units = null` |
| **Dtypes & Quant** | `weight_dtype = "bf16"`, `compute_dtype = "bf16"`, `reduce_dtype = "fp32"`, `grad_dtype = "bf16"`, `master_dtype = "none"` (`none \| fp32`), `moment_dtype = "bf16"`, `quant_bits = null` (`null \| 2 \| 3 \| 4 \| 8`), `quant_group_size = 64`, `quant_scale_dtype = "bf16"` |
| **PEFT** | `trainable_scope = "full"` (`full \| head_only \| lora`), `lora_rank = 8`, `lora_target_patterns = []`, `head_roles = ["head", "fc"]` |
| **Optimizer** | `optimizer = "adamw_fused"` (`adamw_foreach \| adamw_fused \| adamw_single \| sgd \| adafactor`), `amsgrad = false`, `sgd_momentum = 0.9`, `zero_grad_set_to_none = true`, `resident_grad_budget_bytes = 0` |
| **FSDP2 / Overlap / Offload** | `cpu_offload_params = false`, `cpu_offload_optimizer = false`, `reshard_after_forward = true`, `all_gather_dual_buffer = true`, `fwd_prefetch = 0`, `bwd_prefetch = null`, `async_reduce_scatter_overlap = true`, `hsdp_defer_replica_sync = null` (`bool \| null`), `activation_offload = false`, `activation_offload_prefetch_window = 2` |
| **Explicit Runtime** | `base_runtime_bytes = 0`, `init_workspace_bytes = 0`, `op_workspace_bytes = 0` (must remain `0` unless verified from driver/kernel source) |
| **Local policies** | `main_grad_dtype` sizes persistent gradient storage. `unit_reduce_dtypes` maps exact module group names to communication precision. `gradient_as_bucket_view` controls PyTorch DDP storage. `fsdp_root_unit` names the FSDP1 root group. All are optional. |
| **Backend** | Optional `backend` object for device, dispatch, tied gradients and event workspaces. See below. |

### Mesh and communication groups

`TrainingPlan.fsdp_mesh_ndim` defaults to null. For native PyTorch FSDP2, use 1 for a flat shard mesh and 2 for a replica-by-shard mesh. Even a size-one replica dimension creates a group. `dp_replicas` counts replicas and cannot establish group existence by itself. Check `framework_profile.audit.mesh` for the inference source or strategy fallback. Conflicting explicit and inferred dimensions need reconciliation. If units use different meshes or lifetimes, declare their events separately in a framework program.

On the immediate reduction path, a group can retain the original device shard until its wait or final callback, including across conversion, accumulation or host transfer. An alias to the same live gradient costs no extra storage. Delaying the collective itself is a separate scheduling decision.

### Backend allocations

Example plan fragment, conditional on confirmed deployment details:

```json
{"backend":{"hardware":"910B2","cann":"9.3.0","torch_npu":"2.10.0.post7","dispatch":"aclnn","tied_grad_add":"out_of_place"}}
```

Alternatively use `--config train.json --env-profiles env.json --evidence-root inputs`. The resolved training JSON can contain `{"env_profile":"lab","dispatch":"aclnn"}` and the environment file `{"lab":{"hardware":"910B2","cann":"9.3.0","torch_npu":"2.10.0.post7"}}`. Conflicting known values fail. The current embedding rules recognize 910B, 910B2 and 910B4 as DAV_2201 and 950PR and 950DT as regbase. A confirmed rule requires matching CANN 9.2.0 or 9.3.0 and ACLNN. For a recognized device with torch_npu 2.10.x and a missing dispatch or version, the engine can assume the common dense low-precision branch of the compatible releases. Verify `rule.assumed`, `rule.missing` and the alternative impact. Explicit unsupported versions or other dispatches prevent this inference. Workspace signatures retain missing fields. An unknown dispatch does not establish the absence of an accumulator.

Prediction and search are offline. Never start a device probe to resolve a cache miss during prediction. With a verified target and an explicitly supplied offline `workspace_model`, check `framework_profile.audit.workspace_coverage` for each rank. Separate exact descriptors, empirical estimates, conditional reference paths, aliases, explicit communication storage and unknown branches. For `conditional`, verify the implementation, gradients, memory layout, rotary width, grouped execution, tile streams and optimizer variant before accepting the estimate. A missing workspace or a custom kernel with incomplete evidence remains an uncertainty. Calibration logs and training outcomes are not prediction inputs.

1. Set the graph operator's `attrs.layout` to the verified layout before prediction. Leave it unknown if the evidence is missing.
2. In `framework_profile.audit.peak_impact` select the target operator and phase. Only reuse a `signature` when `missing_signature_fields` is empty. Fill missing fields in the original graph or backend and regenerate the signature. Editing just the signature breaks the match.
3. In the plan's `backend.workspaces` list, add an object with the exact `signature`, integer `bytes` and `source` describing the independent data. Use the event's total allocator-visible workspace. Include internal intermediates already counted by the fallback. Recheck changed plans and rerun. The reported alternative restores the fallback. Unmatched records produce warnings.

For bias-free linear layers, verify the installed implementation, contiguous ND inputs, output gradient and weights, requested gradients, device, dispatch, cube math mode and library versions. `query-matmul-workspace` supports the ACLNN sequence that computes the transposed-input weight gradient first and the input gradient second. Use the trusted locally compiled `src/probes/matmul_workspace.cpp` on a matching idle Ascend device only when device use is authorized. It allocates empty operands to query planning metadata without launching the matmuls. `--node` outputs one backward workspace record. `--all-linear` queries distinct forward and backward calls and writes a reusable `--hardware-profile`. Set `linear_layout=ND` in the backend only if verified for every unannotated linear site. Check `cube_math_type` against the target runtime. Preserve skipped sites as unknown. A planning request can be counted toward allocated only when the runtime uses the tracked allocator for that workspace. Never add the two sequential workspaces together.

```bash
python scripts/predict_memory.py query-matmul-workspace --summary diagnostic/prediction_summary.json --node <linear-id> --device <logical-device> --math-type <verified-mode> --query-tool <local-probe> --out workspace.json
```

For grouped linear weights, index the selected NPU grouped matmul implementation along with the training configuration and model source. Inspect `audit.operator_storage` for eager normalization and recurrent saved tensors, and gradient layout copies. `copy_transposed_grad=true` is an explicit grouped-matmul assumption for a transposed gradient view copied into contiguous parameter layout. Never also charge that copy as kernel scratch. Existing custom node outputs and saved storage declarations take precedence over automatic expansion. Recheck fused, export, cache and sequence-sharded branches separately.

### Graph-Side vs. Plan-Side Responsibility Split
- **Belongs in `ModelGraphSpec` JSON** (architecture & op behavior): `attention_impl` (choosing `softmax` + `matmul` vs `flash_attention`), `loss_impl` (`cross_entropy` vs `chunked_cross_entropy`), `attrs.release_logits_before_backward` + `release_inputs_after_forward`, `attrs.backward_accum_dtype` on `embedding`, and block-level `checkpoint: true|false`.
- **Belongs in `TrainingPlan` / `RuntimeSpec` JSON** (trainer & runtime behavior): `grad_accum_steps`, `grad_sync_mode`, `num_steps`, dtypes, parallelism/sharding, `all_gather_dual_buffer`, `bwd_prefetch`, offload, and optimizer mode.

### Prefetch windows

`bwd_prefetch` omitted or `null` selects the preset: one previous unit for multi-shard eager PyTorch 2.10 FSDP2, zero otherwise. Check `plan_summary.effective_bwd_prefetch`. Explicit integers override this: `0` disables lookahead; `k` admits up to `k` distinct future wrap units in execution order, skipping current units, duplicates and empty blocks. The window is local to a stage, pass and microbatch. For separate attention/MLP wraps, `2` usually means two submodules, not two layers. See the [interleaved block example](source_to_graph_guide.md#5-compact-multi-layer-json-dims--repeat--first_replace).

### Gradient Accumulation Semantics (`grad_accum_steps` & `grad_sync_mode`)
- Under FSDP2 with `grad_sync_mode = "every_microbatch"` (PyTorch 2.10 default when `requires_gradient_sync=True`), each microbatch calls `_root_post_backward_final_callback` at the end of `loss.backward()`, draining in-flight `reduce_scatter` async comm buffers (`fsdp.foreach_reduce`) before the next microbatch's `forward` begins, while keeping accumulated local `.grad` shards (`accum_grads`) until `optimizer.step()` + `zero_grad()`. Consequently, microbatch 1 (`ga=1`) lacks pre-existing `.grad` shards during backward, whereas `ga >= 2` carries 1x sharded `.grad` into microbatch >=2 and converges to an identical steady peak for `ga=2, 4, 8`.
- Set `grad_sync_mode = "last_microbatch"` when the training script wraps microbatches `0..ga-2` in `set_requires_gradient_sync(False)` (`no_sync`) under HSDP, deferring cross-replica DP AllReduce until the last microbatch.

## 5. Composable `RuntimeSpec` JSON Schema

Supplied inline under `TrainingPlan.runtime_spec` or standalone via `--runtime-spec <path.json>`:

- `profile_id`, `framework`, `version`, `source_references`, `semantics_notes`
- `param_shard_mode`, `grad_shard_mode`, `opt_shard_mode` (`"auto" | "replicated" | "fsdp"`)
- `persistent_grad_buffer` (`null | true | false`), `separate_param_grad_copy` (`bool`)
- `release_backward_ag_after_copy` (`null | true | false`): inherit the preset, release the backward AllGather result after copy-out, or follow `all_gather_dual_buffer`. This does not control when the unpacked weight is resharded.
- `keep_comm_buffer_on_noreshard` (`bool`), `defer_dp_allreduce_to_root` (`null | true | false`): auto, retain through root callback, or immediate. An explicit `TrainingPlan.hsdp_defer_replica_sync` takes precedence. See [single-replica behavior](framework_profiles.md).
- `optimizer_temp_mode` (`"auto" | "foreach_1x" | "single_per_param" | "flat_single_2x_plus_fp32_grad" | "fused_0x"`)
- `tp_default_all_params` (`bool`), `tp_rules`: `[{pattern, match_field, tp_size, ep_size, shard_divisor_override}]`
- `resident_buffers`: `[{name, nbytes, category, dtype, reason}]`
- `custom_hooks`: `[{name, phase, nbytes, module_pattern, category, dtype, release_at}]`

## 6. Prediction Outputs (`write_prediction_bundle`)

1. `prediction_summary.json` (`mempred-v2`): `framework_profile` (with resolved `runtime_spec`), `model_summary`, `plan_summary`, `static_ledger`, `cold_peak`, `steady_peak`, `phase_peaks`, `reserved_lower_bound` (`lower_bound_bytes = steady_peak.peak_bytes`, `allocator_fragmentation = "unknown"`), and `unknown_items`.
2. `event_table.csv` & `event_table.md`: Monotonically sorted by `event_id` with `before_bytes`, `alloc_bytes`, `peak_bytes`, `free_bytes`, `after_bytes`, `resident_bytes`, `dynamic_bytes`.
3. `curve_report.html`: Standalone HTML/SVG timeline report.
4. `seal.json` (`mempred-seal-v3`): Cryptographic manifest hashing all artifacts and all `src/mempred/**/*.py` source files into `bundle_sha256`.
