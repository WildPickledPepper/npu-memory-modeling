---
name: npu-memory-modeling
description: >-
  预测给定训练或推理配置的每卡 NPU/GPU 显存峰值、静态常驻量和峰值来源。
  适用于已有模型源码、训练脚本、配置或计算图，需要判断能否放下、定位显存峰值或复核指定方案的请求。
  Predict peak allocated memory for a fixed workload, audit source and framework events, or replay allocator snapshots.
---

# Source-Driven NPU / GPU Peak Memory Modeling

For a blind prediction, read only pre-run inputs, implementation sources and modeling guides. Skip Step 6 and all historical validation files, benchmark results and previous predictions. The predicting agent owns source review and corrections **before** sealing. Do not delegate a run-and-seal script followed by spot checks. Permit edits to working copies of the graph, plan and event program. Keep the inputs, engine and Skill unchanged. Seal before looking up measurements. Disclose any accidental exposure and repeat with a fresh agent and isolated inputs.

Predict per-device training or inference memory without running the workload. **Simulation is offline; source lookup is a separate step.** Unless network access is restricted, retrieve missing public implementations before estimating. Use the repository containing this Skill and `src/mempred`; the wrapper does not bundle the engine. Run commands below from the Skill directory. Keep it read-only. Create a fresh working directory outside the Skill for each task, for example `../../outputs/my-run`. Write all inputs, generated files and reports there. Never reuse an earlier run directory.

**Before calculating any peak**, inventory the actual training entry/config, model code, framework code (including wrappers) and backend separately. Missing from the workspace does not mean private or offline. A workspace boundary limits where files are read/written, not access to public code unless explicitly stated. Do not send user files or private identifiers to public services. If search or web fetch fails, try `fetch-source` over HTTPS or Git against the official repository for **each** missing public component. Follow the [lookup and fallback contract](./references/fact_pipeline.md). Use `predict` or `run_prediction` for verified predictions. Keep the supplied configuration fixed. For requests to choose a configuration from a model and hardware budget, use `npu-memory-search`. When checking a selected candidate, use its exported graph and plan once, without reapplying search options.

Core formulation:

`Peak Allocated Bytes(t) = Resident Static Base (Y1..Y7) + Instantaneous In-Graph & Off-Graph Dynamic Storage(t)`

Check the device with `python scripts/predict_memory.py hardware-capabilities --hardware A3` or the actual model name. Use `--hardware` or `--hardware-profile` consistently during graph review and prediction. When host access is available, `probe-hardware --device 0 --out ../../outputs/device.json` records one logical device's model and total memory. Verify the active kernel API and CANN version separately. Keep external HCCL buffers and safety margins separate from allocated peaks. Inspect `framework_profile.audit.hardware` for assumptions and remaining budget.

## Core Principle: Composable On BOTH Model Side and Framework Side

Never assume the tool already has a hard-coded template for your model OR your distributed trainer:

1. **Model side (source review of `ModelGraphSpec`)**:
   - Read `config.json`, `modeling_*.py`, and `.safetensors` headers offline; construct a `ModelGraphSpec` JSON from 25 PyTorch ATen primitives + `custom_op` (never guess hidden fallback sizes).
2. **Framework side (audit before simulation)**:
   - Start from the user's actual entry point, installed version, wrappers, patches and config. Never select a preset just because a class or argument has a familiar name.
   - For new or modified schedules, use `framework_profile: "custom"` and write [FrameworkSpec events](./references/framework_program.md). `RuntimeSpec` handles placement and optimizer options, not the event order. Do not edit the engine to fit a target. If the schedule cannot be expressed, stop and describe the missing operation.
   - Explicit built-in presets are for reproducible baselines or a source-matched implementation. Check the schedule assumptions and coverage in the report.

Before constructing a new framework model, run `python scripts/predict_memory.py framework-baselines --framework mindspeed` with the target framework name, or omit the filter to list all presets. Match the release, strategy, patches and active branches. Follow `inherits`, `profile.source_references` and `review` to check applicability. Reuse applicable placement and lifecycle rules. Derive sizes, rank-local layouts and event lifetimes for each workload. Keep measurements in scoped validation evidence. Never seed a prediction with a prior measured peak or treat inherited rules as verified target behavior.

## 6-Step Agent Workflow

**Default for reviewed predictions, including single cases.** Use `review-batch` to manage the steps below. Follow the [batch protocol](./references/source_to_graph_guide.md#batch-protocol). Create a declarative manifest, inspect `review.md`, `queue.json` and the indexed sources, then submit only decisions and necessary edits. Do not write a Python loop for ordinary preparation, candidate handling, retries, reuse, timing or sealing. Let the tool group matching evidence within one authorized batch. Use a separate output directory per independent reviewer. Continue reading outside the suggested snippets when the active implementation requires it.

```bash
python scripts/predict_memory.py review-batch --manifest JOBS.json --evidence-root INPUT --out WORK
python scripts/predict_memory.py review-batch --manifest JOBS.json --evidence-root INPUT --out WORK --responses DECISIONS.json --seal
```

Repeat the second command with fresh responses for remaining questions. Inspect the per-case states, including `candidate`, `blocked` and `error`. A successful command can still leave open work. The individual commands below remain available for investigation, source recovery, custom graph development and standalone reviews. Never turn a failed review into an unreviewed primary prediction.

### Step 1: Confirm Metric Scope & Prediction Fields
- For batches, enumerate the supplied case index. Resolve the index and its referenced input paths relative to `--evidence-root`. Keep distinct cases sharing a model. Report a result or specific blocker for every requested ID.
- Use `predict --all-ranks` to generate `ranks.json` for an unsealed diagnostic sweep. Check `rank_devices` (physical device by global rank) and `rank_order` (global ranks in DP, PP, CP, TP mesh order, TP fastest). Missing physical mapping is unknown. Compare `worst_ranks`, `cold_worst_ranks`, `steady_worst_ranks` and `rank_spread_bytes`. For formal predictions, review each rank with its actual plan, device and stage. A bound program requires a matching binding per rank.
- Only set `tp_splits` (positive widths by parameter owner), `cp_lengths` (local sequence lengths), `ep_expert_counts` (local expert counts), or `ep_dispatch_splits` (post-routing source-by-destination row counts by dispatch node ID) with evidence or as explicit scenarios. Verify split sums, group order, variable-size collective support, and the inverse backward exchange. Verify ZeRO optimizer groups, ordering and alignment separately from per-parameter ZeRO-3 partitions.
- For EP without observed splits, report both the balanced assumption and the independent `ep_upper_bound` scenarios from `predict --all-ranks`. Check equal source batches, distinct top-k, expert ownership, capacity padding and grouped execution. Inspect `dispatches` and disclose `all_rows` fallbacks or unresolved paths. Never sum independent maxima or promise physical memory safety. Use `ep_routing=upper_bound` for a dedicated stress plan. Omit `ep_routing` with explicit splits.
- Target metric: per-rank logical device `allocated` bytes (`metric_scope = "logical_device_allocated_bytes"`).
- Allocator `reserved` caching/fragmentation is **never fitted empirically**; only the physical lower bound `reserved >= peak_allocated` (`reserved_lower_bound`) is emitted, with fragmentation noted in `unknown_items`.
- Read [Schema & Field Reference](./references/schema_and_fields.md) for the exact `ModelGraphSpec`, `RuntimeSpec`, and output contracts.

### Step 2: Extract facts and check what the extractor missed
Follow the [source lookup checklist](./references/fact_pipeline.md). Blindness excludes measurements and prior answers, not public implementation code. Check **training entry/config**, **model implementation**, **framework implementation** and **backend/kernel** separately. A config is not a forward method. A training script is not the implementation of the library it calls.

Inspect supplied and installed files first. If a public implementation is missing, retrieve and read the matching official source (GitHub, GitCode or official release archive), respecting network and workspace restrictions. Use only public identifiers in queries. Record revision and hash, check wrappers and patches, and follow the active branch. Never infer a unique implementation from a package version alone. Do not substitute `main`, a recipe or a preset for source lookup.

Use `extract-facts` on the **resolved trainer config**, entry point and implementation files. It emits locked fields, provenance, candidate sites and review questions. Never supply a guessed training plan as if it were the original config. Resolve conflicts at the source. When model source and original model JSON are available, run `inspect-source` together on them before writing any shapes. Keep the trainer input (`--config`) separate from the model input (`--model-config`).

```bash
python ./scripts/predict_memory.py inspect-source \
  --model-source <path/to/modeling_*.py> \
  --model-config <path/to/config.json> \
  [--base-model-config <full-base.json>] [--module-source <factory.py>] \
  [--config-section text_config] [--train-script <path/to/train.py>] \
  --out ../../outputs/my-run/model-review.json

# Optional: extract exact tensor manifest skeleton from local safetensors headers (reads 8B + JSON header only)
python ./scripts/predict_memory.py extract-safetensors \
  --weights-dir <path/to/weights> \
  [--out ../../outputs/my-run/manifest.json]
```

Check `model_source.config_bindings` first. Supply the trainer to check explicit config class selection. Verify `configuration_source` against the installed version. Use `--config-source` for an imported configuration module outside the model directory. Follow `review` to the cited lines for missing fields, dynamic accesses, possible writes and unresolved dimensions. Check `layer_candidates`, `parameter_candidates` and `factory_candidates` against each caller, active branch, repeated layer and shared weight. Keep factory dimensions global until placement is verified. Never merge `variants` into one shape or count inactive declarations. The inventory includes inactive code and can miss indirect calls. Record any remaining assumptions. Use the same JSON and optional section for graph extraction and prediction. Avoid copying JSON values into a signature.

Start the graph's parameter list from `model_source.config_bindings.parameter_inventory.parameters`. Check `scope`, `status`, `dtype_source`, `assumptions` and `review` before use. Preserve shared names and `tied_to` links. Treat these rows as pre-sharding candidates. Review additional parameters, buffers, module groups, trainability, parallel placement and lifecycle independently. If expansion is unresolved, use the lexical evidence and document any additions.

### Step 3: Build a Source-Derived `ModelGraph` JSON (or `ModelGraphBuilder`)
Try `extract-graph` first. For a decoder use `"architecture": "decoder"` in the signature and supply the original model JSON. Pass `--facts` and `--evidence-root` at extraction time to bind indexed training settings, including operator selection and collator guards. Index the trainer YAML, registry and collator implementations. Check forward sites, active layer types, aggregate operators and `unknown_items` before prediction. For unsupported constructs, inspect the indicated source, config and backend kernel, then complete the graph explicitly. Never omit an unrecognized operation.
- Follow [Source-to-Graph Guide](./references/source_to_graph_guide.md) for mapping `__init__` -> `manifest.parameters` / `manifest.buffers` and `forward()` -> `blocks` / `ops`.
- Use `repeat` + `dims` to keep multi-layer graphs compact, and use `custom_op` for any non-standard operator whose exact tensor shapes/dtypes are observed in source.
- **Backend kernel audit for low-precision embedding**. Check the active backward implementation and any full-size accumulation storage. Supply the indexed kernel citation and dtype described in [the fact pipeline](./references/fact_pipeline.md). Use the original training contract if it explicitly specifies this behavior. Never add a guessed field to the input.
- If local `.safetensors` exist, verify your manifest element-for-element and shape-for-shape:

```bash
python ./scripts/predict_memory.py verify-manifest \
  --model-graph <model_graph.json> \
  --weights-dir <path/to/weights>
```

### Step 4: Audit the trainer and write the lifecycle
Read the [event contract](./references/framework_program.md) and [worked sample](./examples/demo_framework.json). Use `inspect-framework` with the same `--facts` throughout. Reviewers must try to disprove the proposed branch, storage ownership and release order before `bind-review`. A digest cannot prove a human-language explanation. Follow these anti-hallucination safeguards:

- **Conservative Python Lifetime Rule**: Never place `release` before a subsequent `allocate` unless the cited Python lines explicitly free the tensor (`del`, `= None`, `resize_(0)`, `reshard`/`free`/`release`/`clear`/`pop`). Otherwise keep storage live until phase end / function exit. When the source has conditional skip guards (`is_root`, `world_size == 1`, `reshard_after_forward`), verify whether any wrap unit skips release and write unit-scoped rules instead of a single wildcard `*`.
- **Check source coverage**. Inspect `source_analysis.source_coverage`. The analyzer reads whole indexed files and expands partial function spans for reference discovery only. If terminal output is clipped, save the numbered excerpt and run `python scripts/predict_memory.py source-window --facts facts.json --evidence-root INPUT --source module.py --lines 10 90 --excerpt shown.txt --out recovered.json`. Read the recovered lines. A missing or changed original requires new source evidence and fresh facts.
- **Trace storage ownership**. Follow `source_analysis.reference_paths` through aliases, returned values and state objects. Check guards on the save and every `clear_sites` entry. These are possible paths. Clearing one field can leave another reference live. Check the actual mesh passed to the wrapper and the group used by each unit in [the topology fields](./references/schema_and_fields.md#mesh-and-communication-groups).
- **Release lifetime**. Both presets and explicit programs run release checks. Inspect `release_impact`, skipped trials and `joint_impact` in the audit, or run `sensitivity --check-releases`. Check the joint peak even if neither change alone raises it. Entries marked `stress_test` explore hypothetical overlap with the next allocation. Verify the implementation before changing the plan. For an asynchronous reference held to the end of the backward callback, set `"until":"final_callback"` on the relevant backward release in an event program.
- **Follow the calls**. Index callers and helpers in both fact extraction and framework inspection. Review `check-framework` → `source_analysis`. Check every reported guard against each unit's actual process group. Model a live temporary consumed by a copy with [copy_temp](./references/framework_program.md), or document the evidence for its absence. Inspect unresolved calls and other allocation hints before sealing. A clean syntax check cannot establish call coverage.

Use `sensitivity` for additional or joint alternatives. Report each unresolved branch with its chosen fallback and effect. Never silently substitute FSDP2.

Answer these **6 Framework Source Audit Questions** by reading the training script and framework code, then compose a `TrainingPlan` (+ inline `runtime_spec` or standalone `--runtime-spec <spec.json>`):

1. **Per-Tensor Sharding Scope**: Are `weight`, `grad`, `optimizer` globally sharded, partially TP-sharded (e.g. FFN-only via `tp_default_all_params=false` + `tp_rules`), or independently sharded (`param_shard_mode`, `grad_shard_mode`, `opt_shard_mode`, `ep_size`)?
2. **Resident Static State (`Y1..Y7`)**: Which gradient buffers persist across steps even if `zero_grad(set_to_none=True)` is called (`persistent_grad_buffer`: DDP Reducer buckets, ZeRO-3 partitioned grads, Megatron `main_grad`)? Are there fixed communication buckets (`resident_buffers` like DeepSpeed `reduce_bucket_size * 2`)?
3. **Separate Autograd `.grad` Copy**: Does DDP/Accelerate allocate a separate `param.grad` alongside persistent buckets (`gradient_as_bucket_view=False` -> `separate_param_grad_copy=true`)?
4. **Forward / Backward Collectives Retention**. How many distinct wrap units are prefetched in each direction (`fwd_prefetch`, `bwd_prefetch`)? When are `all_gather` buffers freed? Does a group retain the pre-cast `reduce_scatter` output after immediate communication? Independently check whether communication itself waits for the root callback (`defer_dp_allreduce_to_root`).
5. **Optimizer Scratch Allocation Mode**: How does `optimizer.step()` allocate temporaries (`foreach_1x` for PyTorch foreach AdamW, `single_per_param`, `flat_single_2x_plus_fp32_grad` for DeepSpeed ZeRO flattened sub-groups, or `fused_0x`)?
6. **Pipeline Schedule, Gradient Accumulation & Custom Hooks**:
   - Does `gradient_accumulation` sync on every microbatch (PyTorch FSDP2 default `grad_sync_mode="every_microbatch"`, draining `pending_rs` at each microbatch's `_root_post_backward_final_callback` while keeping accumulated `.grad` shards) or defer HSDP sync via `no_sync` (`grad_sync_mode="last_microbatch"`)?
   - Does PP use `1f1b` or `fill_drain` (`pp_stage_groups` + `pp_stage` per rank)? Does the unseen framework allocate extra stage/step hooks expressible via `custom_hooks`?

Check [field names](./references/schema_and_fields.md) and [preset boundaries](./references/framework_profiles.md). Keep `base_runtime_bytes = 0` unless explicitly known. In program mode express transfers, callbacks and scratch as events, not legacy `custom_hooks`.

### Agent review before Step 5

Treat the generated graph as a draft, even when extraction succeeds. The agent must independently walk the active training call path and compare it with the draft. Include missing branches and tensors that produced no warning. Review each distinct implementation and guard, including the input, the first and last layer, transitions between layer types, shared parameters and the loss. Check the exact environment binding, collective groups, and parameters per wrapper. For each aggregate operation derive forward intermediates, saved tensors, aliases, backward scratch and releases from the actual code. Split nodes or correct the working graph whenever evidence permits. Preserve symbolic dimensions. A graph that fails extraction may be built manually.

Use [the graph review procedure](./references/source_to_graph_guide.md#agent-review) with the final plan and the same facts. Prefer `patch-graph` for local edits. Supply `--draft-plan` when revising the original plan. Resolve source order, prefetch defaults and every conflicting tensor before binding. For related configurations within the same authorized workload, `--reuse-review` can prefill unchanged checks. Independent blind trials must start fresh. Never reuse another prediction, a measurement or a prior answer in a blind trial.

Use `predict --quick` for intermediate diagnostics only. For a requested primary peak, `predict --peak-only` keeps the full main timeline and seal checks and skips alternative simulations. Omit both flags for the full sensitivity report. Always use `--require-graph-review` for reviewed predictions. Address every `graph_review.blockers` item before sealing. If an active operation cannot be represented or the workload cannot be identified, report a blocker.

When `--options` changes the graph or plan, use `review-graph --options` on the bound base graph, inspect the materialized candidate, then bind the candidate worksheet. Apply the same options once at prediction. A registered parameter does not establish an active execution site. For changed operators account for displaced forward storage, saved tensors and backward temporaries. For hook overrides verify which units existed when each setter ran. Keep the source inventory separate from workload-specific decisions.

### Step 5: Compute Static Ledger, Run Timeline Sweep & Seal Artifacts
`static --compact` keeps the summary and totals but omits `entries` and `group_bytes`. Omit this flag to audit individual storage entries.

```bash
python ./scripts/predict_memory.py static \
  --model-graph <model_graph.json> \
  --plan <plan.json> \
  --facts <facts.json> --evidence-root <source_root> \
  [--runtime-spec <runtime_spec.json>] \
  [--compact]

python ./scripts/predict_memory.py predict \
  --model-graph <reviewed.json> --require-graph-review \
  --plan <plan.json> \
  --framework-spec <framework.json> --evidence-root <source_root> \
  --facts <facts.json> \
  [--runtime-spec <runtime_spec.json>] \
  [--weights-dir <path/to/weights>] \
  --out <output_dir>
```

For indexed workloads, keep `--case-index`, `--case-id` and environment metadata in the facts. Compare `framework_profile.audit.comparison_inputs` against the trainer, including rank, device and actual microbatch count. Resolve discrepancies before calling the run a matched comparison. Report unresolved assumptions even when a numerical prediction is available.

Check the actual wrapper for each group. Use [framework profiles](./references/framework_profiles.md) for flattened root handles, DDP bucket views, gradient cleanup and module-local precision. Keep `grad_dtype`, `main_grad_dtype` and `unit_reduce_dtypes` separate. Verify any assumed ACLNN branch against the installed runtime.

Presets omit `--framework-spec`. Supply `--facts` or pass the original `--config`, `--trainer`, `--source` or `--case-index` with `--case-id` and optional `--env-profiles` directly. In `prediction_summary.json`, open `framework_profile.audit`. Inspect its `source_analysis`, `review_queue`, `unverified_plan_values`, `peak_impact` and `assumptions`. Check [backend signatures](./references/schema_and_fields.md#backend-allocations) before adding workspace data. Resolve high-impact gaps against matching sources and rerun. If a plausible alternative changes the peak, report the baseline and conditional impact separately. Unknown scratch included as zero leaves the total uncertain. Check the output files below.
1. `prediction_summary.json` — static ledger (`Y1..Y7` + CPU), cold/steady peaks, phase peaks, live blocks, `framework_profile` (with resolved `runtime_spec`), `reserved_lower_bound`, and `unknown_items`.
2. `event_table.csv` contains the full timeline. `event_table.md` summarizes assumptions, sensitivities and the 40 highest events in execution order.
3. `curve_report.html` — standalone HTML/SVG memory curve.
4. `seal.json` — SHA-256 hashes of every artifact and engine source file (`mempred-seal-v3`). **Seal before running hardware.**

#### Default User-Facing Report Contract
Unless the user requests a different format, report concisely per requested case ID:
1. Case ID, input coverage and assumptions affecting the conclusion,
2. Static base (`resident_steady_bytes` in GiB),
3. Steady peak & cold peak (GiB),
4. Steady peak trigger (`op` / `phase`),
5. `seal.json` SHA-256 of `prediction_summary.json` & output directory path,
6. Report untraced calls, unchecked dimensions and unknowns that could affect the peak. Distinguish the predicted trigger from a measured stage. During validation compare live storage and release order even if peak bytes match.

### Step 6: Optional Post-Seal Replay of a User-Supplied Snapshot
```bash
python ./scripts/predict_memory.py replay-snapshot <snapshot.pickle> [--device 0] [--release free_requested]
```

- Run `bash ./examples/run_examples.sh` for the [synthetic examples](./examples/run_examples.sh). The script writes a fresh folder under the repository's `outputs/`.

## Strict Guardrails
- **Never hardcode model shapes or unseen framework hacks**: if an architecture detail, distributed collective, or backend kernel workspace is unknown from source/config, record it explicitly in `unknown_items` (or compose a declarative `ModelGraphSpec`/`RuntimeSpec` JSON once verified in source).
- **Never add empirical constants or multipliers**: do not fit `reserved` ratios, measured runtime residuals (`base_runtime_bytes`), or snapshot-tuned multipliers.
- **Any discrepancy found via `replay-snapshot`** must be traced back to the exact model source line or framework/kernel mechanism — never patched with ad-hoc per-case workarounds.
- **Keep private data out of deliverables**: strip host IPs, usernames, credentials, and private paths.
