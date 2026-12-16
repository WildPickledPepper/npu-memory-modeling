# Schema, Output Fields, and Static Accounting Reference

## 1. Two-Stage Decomposition

`mempred` strictly separates **Step 1 (Static Resident Base)** from **Step 2 (Instantaneous In-Graph + Off-Graph Peak)**:

- **Total Capacity at Event $t$**: `allocated_bytes(t) = resident_bytes(t) + dynamic_bytes(t)`.
- **Conservation Invariant (`MemoryGraph.sweep`)**:
  - Every `StorageBlock` follows inclusive lifetime (`born_event` allocation before freeing `last_event` inputs).
  - Non-resident pinned blocks must all be explicitly freed before step end; at sweep end `after_bytes == resident_steady_bytes`.
  - At every peak (`cold_peak`, `steady_peak`), `reconciled_live_bytes == sum(live_blocks) == peak_bytes` byte-for-byte.

## 2. Step-1 Static Resident Ledger (`Y1..Y7` + CPU)

Computed per rank in `src/mempred/static_model.py`:

| Field | Name | Meaning & Placement Rule |
|---|---|---|
| `y1_weight_bytes` | $Y_1$ Weights | Local un-offloaded parameter shards (`chunk_dim0_numel` along dim 0, tied weights deduplicated). `0` if `cpu_offload_params=true`. |
| `y2_master_bytes` | $Y_2$ FP32 Master | Independent FP32 master weight shards when `master_dtype="fp32"` and `weight_dtype != "fp32"`. |
| `y3_optimizer_bytes` | $Y_3$ Optimizer State | Cold init = `0`; steady = AdamW `m,v` (`+max` if `amsgrad`) in `moment_dtype`, SGD momentum, or Adafactor factored tensors. |
| `y4_grad_buffer_bytes` | $Y_4$ Persistent Grad Buffer | Non-zero only when `zero_grad_set_to_none=false` (and not CPU-offloaded) or bounded `resident_grad_budget_bytes`. |
| `y5_model_buffer_bytes` | $Y_5$ Model Buffers | Replicated persistent device buffers (e.g., RoPE `inv_freq`, BatchNorm stats). |
| `y6_other_buffer_bytes` | $Y_6$ Other Resident Buffers | Explicit runtime context (`base_runtime_bytes`). |
| `y7_padding_meta_bytes` | $Y_7$ Shard Padding & Quant Meta | Uneven dim-0 chunk tail padding + quantization group scales (`ceil(n/g) * scale_width`). |
| `resident_init_bytes` | $S_{\text{init}}$ | Sum of `Y1 + Y2 + Y4 + Y5 + Y6 + Y7` before lazy Step-1 optimizer allocation. |
| `resident_steady_bytes` | $S_k$ | Sum of `Y1..Y7` after Step-1 optimizer initialization. |
| `cpu_resident_bytes` | Host Resident | Sum of host-only tables (e.g., PLE N-gram under `vp_host_by_cpu`) and CPU-offloaded `weight`/`master`/`opt_state`. |
| `model_state_capacity_bytes` | Pre-Offload Capacity | Device+offload capacity breakdown (`weight`, `master`, `optimizer_state`, `gradient`). |

Joint configuration interaction helper:
`compute_interaction(model, p00, p10, p01, p11) = F11 - F10 - F01 + F00`.

## 3. Confirmed Output Files (`write_prediction_bundle`)

1. `prediction_summary.json`:
   - `schema_version` (`"mempred-v1"`), `metric_scope` (`"logical_device_allocated_bytes"`), `rank`, `device_id`
   - `model_summary`, `plan_summary`, `static_ledger`
   - `cold_peak` (Step 1) and `steady_peak` (Step $\ge 2$) with `event_id`, `step`, `phase`, `source`, `module`, `op`, `peak_bytes`, `by_category_bytes`, `top_live_blocks`
   - `phase_peaks` (`step{N}:{phase}` breakdown)
   - `reserved_estimate_band` (`low_bytes`/`high_bytes`, separate from `allocated` accuracy)
   - `unknown_items`
2. `event_table.csv` & `event_table.md`: Sorted monotonically by `event_id` with `before_bytes`, `alloc_bytes`, `peak_bytes`, `free_bytes`, `after_bytes`, `resident_bytes`, `dynamic_bytes`.
3. `curve_report.html`: Standalone HTML/SVG interactive curve visualization.
4. `seal.json`: Cryptographic manifest (`mempred-seal-v1`) recording `created_utc`, `artifacts_sha256`, `engine_source_sha256`, key peak fields, and canonical `bundle_sha256`.
