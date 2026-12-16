---
name: npu-memory-modeling
description: >-
  Zero-calibration offline static ledger, in-graph/off-graph DAG construction, and
  per-device peak GPU/NPU training memory predictor. Use when the user asks to
  predict or explain per-card static base memory, peak allocated memory size and
  operator/phase location, compare FSDP2/HSDP/EP/TP/PP/offload/recompute plans,
  inspect open-source model configs/sources or safetensors headers without running on hardware,
  or safely replay PyTorch/torch_npu allocator snapshots for post-measurement reconciliation.
---

# NPU / GPU Offline Peak Memory Modeling (`mempred`)

Use this workflow to predict per-device training or inference memory **offline**
(**no GPU/NPU execution, no weight tensor loading, and zero实测标定/empirical fitting**).

Core formulation:

`Peak Allocated Bytes(t) = Resident Static Base (Y1..Y7) + Instantaneous In-Graph & Off-Graph Dynamic Storage(t)`

## Workflow Steps

### Step 1: Confirm Prediction Fields & Metric Scope
Verify the requested metric scope and output contract before running any analysis:
- Primary metric: per-rank logical device `allocated` bytes (`metric_scope = "logical_device_allocated_bytes"`), separated cleanly into Step-1 static resident capacity (`Y1..Y7`, plus host-side CPU resident capacity) and Step-2 event timeline peak.
- Allocator `reserved` (caching/fragmentation pool) is reported only as a separate advisory range (`reserved_estimate_band`) and is never mixed into `allocated` byte predictions.
- Read [Schema & Field Reference](./references/schema_and_fields.md) when you need the exact JSON/CSV schema or interaction term ($J$) definition.

### Step 2: Inspect Open-Source Model Config, Optional Source AST & Safetensors Headers
Inspect the target model offline without importing or executing model Python code:

```bash
python ./scripts/predict_memory.py inspect-model \
  --model-config <path/to/config.json> \
  [--model-source <path/to/modeling_*.py>] \
  [--weights-dir <path/to/model_weights_dir>]
```

- Uses `ast.parse` on `--model-source` (when supplied) to catch hidden config overrides (e.g., hard-coded `num_experts` or PLE vocab sizes) and operator features (`RMSNorm` FP32 upcast, `grouped_matmul`, `gated_delta_rule`, Hyper-Connection).
- Uses `--weights-dir` (when supplied) to read only 8-byte prefixes + UTF-8 JSON headers of single or sharded `.safetensors` files and confirm exact element counts.

### Step 3: Build or Select a `TrainingPlan` Configuration
Construct a declarative `TrainingPlan` JSON (parallel topology `world_size`/`fsdp_size`/`tp_size`/`pp_size`/`cp_size`/`ep_size`, dtypes, optimizer, FSDP wrap granularity, offload/prefetch flags, activation checkpointing, attention impl, and loss mode).
- Reference template: [sample_plan.json](./examples/sample_plan.json)
- Detailed architecture, in-graph AD, and off-graph runtime rules: [Graph & Runtime Rules](./references/graph_and_runtime.md)

### Step 4: Compute Step-1 Static Resident Ledger (`Y1..Y7` + CPU)
Evaluate resident capacity first:

```bash
python ./scripts/predict_memory.py static \
  --model-config <path/to/config.json> \
  [--model-source <path/to/modeling_*.py>] \
  --plan <path/to/plan.json>
```

Check:
- `resident_init_bytes` (before lazy Step-1 optimizer moment allocation) vs `resident_steady_bytes` ($S_k = \sum_{j=1}^7 Y_{k,j}$).
- `model_state_capacity_bytes` vs `cpu_resident_bytes` (when `cpu_offload_params` / `cpu_offload_optimizer` / `vp_host_by_cpu` offload states to host).

### Step 5: Construct Computation DAG + Off-Graph Timeline & Seal Outputs
Run the full event DAG sweep and export artifacts (including sorted operator/event tables, SVG timeline curve, and SHA-256 `seal.json`):

```bash
python ./scripts/predict_memory.py predict \
  --model-config <path/to/config.json> \
  [--model-source <path/to/modeling_*.py>] \
  [--weights-dir <path/to/model_weights_dir>] \
  --plan <path/to/plan.json> \
  --out <output_dir>
```

Confirm outputs in `<output_dir>`:
1. `prediction_summary.json` — static ledger, cold/steady peak bytes & op, phase peaks, live-block breakdown, `reserved_estimate_band`, and `unknown_items`.
2. `event_table.csv` & `event_table.md` — full timeline sorted strictly by contiguous `event_id` (`source` splits `in_graph` vs `off_graph`).
3. `curve_report.html` — standalone HTML/SVG timeline visualization.
4. `seal.json` — SHA-256 hashes of every artifact, engine source files, and canonical `bundle_sha256` (seal predictions **before** running any hardware benchmark!).

### Step 6: Optional Post-Run Snapshot Replay & Benchmark Verification
If hardware allocator snapshots (`.pickle` / `.pkl`) are collected separately after sealing:

```bash
python ./scripts/predict_memory.py replay-snapshot <path/to/snapshot.pickle> [--device 0] [--release free_requested]
python ./scripts/predict_memory.py benchmark --out outputs/qwen4-benchmark
python ./scripts/predict_memory.py benchmark-heldout --out outputs/heldout-dense-benchmark
```

- `replay-snapshot` uses a strict allowlisted unpickler (`SafeSnapshotUnpickler`) that rejects arbitrary Python classes/callables, handles Ascend `workspace_snapshot` segments, and extracts the exact peak trigger stack.
- Review verified cross-model error bounds in [Validation Matrix](./references/validation_matrix.md) and runnable CLI examples in [run_examples.sh](./examples/run_examples.sh).

## Strict Guardrails
- **Never calibrate or fit constants** to hardware measurements; only refine models from verified tensor shapes, dtypes, autograd semantics, or framework source behavior, and re-verify on held-out configs.
- **Keep private data out of deliverables**: strip host IPs, usernames, credentials, and raw private trace paths before committing reports.
- **Flag unknowns explicitly**: vendor runtime persistent workspaces (`base_runtime_bytes`), operator temp buffers (`op_workspace_bytes`), and allocator fragmentation (`reserved`) must be reported honestly rather than guessed.
