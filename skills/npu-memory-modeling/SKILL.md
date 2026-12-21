---
name: npu-memory-modeling
description: >-
  Model-agnostic and framework-composable zero-calibration static ledger,
  source-driven computation graph IR, declarative RuntimeSpec framework composer,
  and per-device peak GPU/NPU training memory predictor. Use when the user asks to
  locate version-matched upstream sources, inspect modeling_*.py / training scripts / safetensors headers,
  audit a trainer and translate its storage lifecycle into FrameworkSpec events,
  build ModelGraphSpec + RuntimeSpec JSONs, predict per-card static base and peak allocated
  memory, minimize peak memory for a model and a fixed card count, or safely replay allocator snapshots.
---

# Source-Driven NPU / GPU Peak Memory Modeling

For a blind prediction, read only the pre-run inputs and modeling guides. Skip Step 6 and all historical validation files, benchmark results and previous predictions. Seal the prediction before looking up measurements. Disclose any accidental exposure and repeat with a fresh agent and isolated inputs.

Predict per-device training or inference memory without running the workload. **Simulation is offline; source lookup is a separate step.** Unless network access is restricted, retrieve missing public implementations before estimating. Use the repository containing this Skill and `src/mempred`; the wrapper does not bundle the engine. Run commands below from the Skill directory. Keep it read-only. Create a fresh working directory outside the Skill for each task, for example `../../outputs/my-run`. Write all inputs, generated files and reports there. Never reuse an earlier run directory.

**Before calculating any peak**, inventory the actual training entry/config, model code, framework code (including wrappers) and backend separately. Missing from the workspace does not mean private or offline. A workspace boundary limits where files are read/written, not access to public code unless explicitly stated. Do not send user files or private identifiers to public services. If search or web fetch fails, try `fetch-source` over HTTPS or Git against the official repository for **each** missing public component. Follow the [lookup and fallback contract](./references/fact_pipeline.md). Use `predict` or `run_prediction` for verified predictions. For configuration selection use the search workflow below. Keep search estimates separate from verification.

Core formulation:

`Peak Allocated Bytes(t) = Resident Static Base (Y1..Y7) + Instantaneous In-Graph & Off-Graph Dynamic Storage(t)`

## Core Principle: Composable On BOTH Model Side and Framework Side

Never assume the tool already has a hard-coded template for your model OR your distributed trainer:

1. **Model Side (100% Source-Driven via `ModelGraphSpec`)**:
   - Read `config.json`, `modeling_*.py`, and `.safetensors` headers offline; construct a `ModelGraphSpec` JSON from 25 PyTorch ATen primitives + `custom_op` (never guess hidden fallback sizes).
2. **Framework side (audit before simulation)**:
   - Start from the user's actual entry point, installed version, wrappers, patches and config. Never select a preset just because a class or argument has a familiar name.
   - For new or modified schedules, use `framework_profile: "custom"` and write [FrameworkSpec events](./references/framework_program.md). `RuntimeSpec` handles placement and optimizer options, not the event order. Do not edit the engine to fit a target. If the schedule cannot be expressed, stop and describe the missing operation.
   - Explicit built-in presets are for reproducible baselines or a source-matched implementation. Check the schedule assumptions and coverage in the report.

## Configuration search

Keep training requirements fixed and alter only the authorized training options. Treat the graph, local shapes, communication and storage lifetimes as derived from each candidate. Reuse unchanged parts, regenerate affected operations when an implementation changes, and run the predictor again. For custom derivations use `mempred.optimize_configurations(fixed, space, predict)` with a single-argument predictor returning the maximum allocated bytes over all ranks and events. Raise `UnmodeledConfiguration` if a required rule is missing and `InvalidConfiguration` for a proven constraint violation.

Read the attention implementation and training settings for `cp_comm_type`. Inspect `cp_policy.source` in each CP candidate. Automatic lowering supports `all_gather`. When the policy is missing, label this assumption and verify it against the active framework branch. Never substitute this rule for a specified ring or other exchange policy. Report `unresolved` separately from rejected and unexplored candidates. If any remain unresolved, qualify the recommendation as best among evaluated configurations.

Start with the general planner for any model. Resolve the fixed workload and inspect the implementation once. Run `python scripts/predict_memory.py search --model-graph MODEL.json --cards N --auto --budget 32 --export-dir EXPORT --out REPORT.json`. Add `--allow-offload` when permitted. For the supported straight-line torch.nn subset use `--model-source model.py --signature signature.json` instead of a graph. Add `loss` equal to `square_mean_loss` or `cross_entropy` to the source signature, plus `labels_shape` for integer CE labels. For complex models build one global graph using the source guide. Never ask for a separate graph for every topology.

The engine derives local projections and attention views from TP axes and emits in-place reductions plus standard CE logit gathering. CP assumes contiguous sequence slices, local queries, gathered K/V and gradient reduce-scatter. Check these assumptions against the implementation, especially ring attention, custom operators and distributed losses. Use `predict --options choice.json --global-batch N` on the original graph and base plan to replay a single search choice. Do not reapply options to exported graphs. Inspect `complete`, `stop_reason` and rejected candidates. Automatic mode defaults to 32 successful simulations with an additional attempt limit. Use explicit `--space` for an exhaustive finite comparison.

When asked “我要用 8 张昇腾卡训练 Qwen3-32B，帮我找出显存峰值最小的训练配置”, run [the dense Qwen3 planner](./scripts/search_qwen3.py) with `python scripts/search_qwen3.py --cards 8 --auto --budget 32 --allow-offload --out ../../outputs/my-run`. The bundled [model dimensions](./examples/qwen3_32b_config.json) come from [Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B/blob/main/config.json). Verify [decoder semantics](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen3/modeling_qwen3.py) against the target. For a different supported dense untied Qwen3 pass its local `--model-config`. Use `--sequence`, `--global-batch`, `--capacity-gib` and `--host-capacity-gib` when supplied. Omit `--allow-offload` if offload is prohibited. When host capacity is unknown label offload recommendations conditional. The default job assumes full BF16 causal LM, eager attention, fused AdamW, one host, sequence 2048 capped at the model limit and one sample per card per update.

For other architectures, inspect the source and build the matching symbolic graph first. Keep model, task, trainable scope, precision, sequence, global batch and optimizer fixed. Both planners accept `--evidence-root DIR --config train.json --trainer train.py --entry FUNCTION` for resolved config and static trainer analysis. Reconcile unsupported flags and review the assumptions. For generic `search`, use `--capabilities` with target allowlists and `--export-dir` for graph and plan files. Permit only supported implementations. For a compatible standalone bias-free projection and FP32 cross entropy, try `"loss_tile_tokens":[0,128]` if loss dominates. For isolated QK-softmax-cast-PV chains use `"flash_attention":[false,true]` only after confirming kernel equivalence. Preserve the original training objective.

Read `recommendations` as IDs into `solutions` (string keys). Report minimum peak, no offload and balanced, including coincident solutions or missing candidates. Balanced uses an operation-count proxy within the allocated cap, defaulting to 110% of the minimum when no cap is supplied. State the host budget and exclusions. Never claim measured performance. For a deployable example run the Qwen3 planner without `--auto` as a separate restricted comparison. Only recommendations with `launcher_compatible=true` export `train.json` for [the torchrun launcher](./scripts/train_qwen3.py). Supply a local HF safetensors directory and contiguous little-endian int64 token stream with one extra token per sequence. Check the exported settings and provide a launch command with the user's learning rate, update count and fresh checkpoint directory. Do not start training as part of search.

For a fixed workload, derive the global batch from the original training inputs first. For example, with four cards and 32 samples per update, run `python ./scripts/predict_memory.py search --model-graph examples/qwen25_0.5b_graph.json --cards 4 --global-batch 32 --out ../../outputs/my-run/search.json`. Supply a matching `--plan` when available. Without one, disclose the PyTorch FSDP2, BF16 and optimizer defaults. With no global batch specified the tool derives it from the starting plan and graph. Report the inferred value and keep it fixed across comparisons. Use the original symbolic graph to vary microbatch size. Use `--space ../../outputs/my-run/space.json` with a file such as `{"fsdp_size":[1,2]}`. Only include CPU offload when permitted.

Check `global_batch = micro_batch × (world_size / (tp_size × pp_size × cp_size)) × grad_accum_steps`. The peak's `microbatch` is an event ordinal. `dp_replicas` counts replica groups. Check `best.plan.sharding_strategy` alongside the shard count. Exit 1 with `best=null` means no evaluated candidate fit the capacity. Read the report and `minimum_evaluated_peak_bytes` if present.

To replay a feasible result, save `best.graph` and `best.plan` as JSON files. The plan starts at rank 0. For the worst rank set `rank=best.worst_rank` and `pp_stage=(rank // (tp_size * cp_size)) % pp_size`. Supply the corresponding physical device ID when known. Use `predict` and compare the maximum over the entire event CSV with `best.peak_bytes`. Check `rank_sweeps` for simulation reuse. A match verifies internal consistency only.

Read `complete`, `remaining`, `history`, `top_ids`, `best`, `assumptions` and the winner's `unknown_items`. Report the worst rank, triggering event, actual settings and effects of changing the peak contributors. With a limited `--budget`, describe the best evaluated configuration. Treat `--capacity-gib` as a logical allocated budget. Keep host memory, throughput, reserved and external allocations separate. Search comparisons are offline estimates. For a source-verified prediction of a winning configuration, review its changed branches and use the prediction workflow below.

## 6-Step Agent Workflow

### Step 1: Confirm Metric Scope & Prediction Fields
- For batches, enumerate the supplied case index. Resolve the index and its referenced input paths relative to `--evidence-root`. Keep distinct cases sharing a model. Report a result or specific blocker for every requested ID.
- Each prediction covers the plan's rank. For a request covering every card, run separate plans with their actual rank, device and stage. For a bound program, regenerate the draft for each changed plan and review its claims and events before binding. Label any symmetry-based extrapolation.
- Target metric: per-rank logical device `allocated` bytes (`metric_scope = "logical_device_allocated_bytes"`).
- Allocator `reserved` caching/fragmentation is **never fitted empirically**; only the physical lower bound `reserved >= peak_allocated` (`reserved_lower_bound`) is emitted, with fragmentation noted in `unknown_items`.
- Read [Schema & Field Reference](./references/schema_and_fields.md) for the exact `ModelGraphSpec`, `RuntimeSpec`, and output contracts.

### Step 2: Extract first, interpret only the gaps
Follow the [source lookup checklist](./references/fact_pipeline.md). Blindness excludes measurements and prior answers, not public implementation code. Check **training entry/config**, **model implementation**, **framework implementation** and **backend/kernel** separately. A config is not a forward method. A training script is not the implementation of the library it calls.

Inspect supplied and installed files first. If a public implementation is missing, retrieve and read the matching official source (GitHub, GitCode or official release archive), respecting network and workspace restrictions. Use only public identifiers in queries. Record revision and hash, check wrappers and patches, and follow the active branch. Never infer a unique implementation from a package version alone. Do not substitute `main`, a recipe or a preset for source lookup.

Use `extract-facts` on the **resolved trainer config**, entry point and implementation files. It emits locked fields, provenance, candidate sites and review questions. Never supply a guessed training plan as if it were the original config. Resolve conflicts at the source. `inspect-source` is a supplementary inventory, not proof of active control flow.

```bash
python ./scripts/predict_memory.py inspect-source \
  --model-source <path/to/modeling_*.py> \
  [--train-script <path/to/train.py>]

# Optional: extract exact tensor manifest skeleton from local safetensors headers (reads 8B + JSON header only)
python ./scripts/predict_memory.py extract-safetensors \
  --weights-dir <path/to/weights> \
  [--out ../../outputs/my-run/manifest.json]
```

### Step 3: Build a Source-Derived `ModelGraph` JSON (or `ModelGraphBuilder`)
Try `extract-graph` on supported single-wrap modules first. For unsupported constructs, inspect the indicated source, config and backend kernel, then complete the graph explicitly. Never omit an unrecognized operation.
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
  --model-graph <model_graph.json> \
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
