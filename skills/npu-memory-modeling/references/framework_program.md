# Modeling an unfamiliar trainer

Keep generated files outside the Skill. Create a fresh working directory such as `../../outputs/my-run` first. Substitute its path for that example throughout these commands.

The agent reads the target implementation. The engine interprets storage events, not Python. A matching framework name, a similar model, or a previous measured peak is not evidence. Keep all inputs and outputs local when inspecting private sources.

## 1. Build and audit a program

Work from the Skill directory. Check the actual launch command, resolved configuration, framework version/commit, installed patches, wrap boundaries and execution mode. Trace calls from the trainer to the active implementations, including overrides. Use `inspect-source` for model/trainer facts. Construct a `TrainingPlan` with `framework_profile: "custom"` and explicit topology, precision, prefetch depths, offload and optimizer. Use `runtime_spec` for the static placement rules and persistent buffers. Check `static` before proceeding.

```bash
python scripts/predict_memory.py inspect-framework --plan ../../outputs/my-run/plan.json \
  --evidence-root <root> --source trainer.py --source runtime/collectives.py \
  --source resolved_config.json --facts ../../outputs/my-run/facts.json --out ../../outputs/my-run/draft.json
# Complete draft.json and independently review the active branches before binding.
python scripts/predict_memory.py bind-review --plan ../../outputs/my-run/plan.json --facts ../../outputs/my-run/facts.json \
  --evidence-root <root> --framework-spec ../../outputs/my-run/draft.json --confirm-reviewed --out ../../outputs/my-run/framework.json
python scripts/predict_memory.py check-framework --plan ../../outputs/my-run/plan.json \
  --evidence-root <root> --facts ../../outputs/my-run/facts.json --framework-spec ../../outputs/my-run/framework.json
python scripts/predict_memory.py predict --plan ../../outputs/my-run/plan.json --model-graph ../../outputs/my-run/graph.json \
  --evidence-root <root> --facts ../../outputs/my-run/facts.json --framework-spec ../../outputs/my-run/framework.json --out ../../outputs/my-run/prediction
```

Use the same `--runtime-spec` overlay in all commands if using one. Paths passed to `--source` are relative to the evidence root. Inspect creates a **new** file, never overwrites work, indexes Python definitions without imports, and marks every question `unknown`. Complete it before running the other two commands. When inputs change, inspect again into a new file and re-evaluate affected choices; never just refresh hashes.

Fill `framework`, `version`, and every evidence entry, including why an empty phase does nothing. Example:

```json
{"status":"source_verified","file":"trainer.py","lines":[20,27],"note":"The active wrapper releases the packed output immediately after copying weights."}
```

- `source_verified` (Python) or `config_verified` (JSON): reference an indexed file and inclusive 1-based line range. Each review digest binds the note, evidence, version, resolved plan, files and ordered phase events. Review again after any change. The checker also tests explicit version constants, simple named release/publish sequences, directly cited config fields, and **early releases before allocations** (requiring `del` / `= None` / `resize_(0)` / `free` / `reshard` / `release` / `clear` / `pop` in the cited Python lines), and emits `audit.warnings` when conditional skip guards (`is_root`, `world_size`, `reshard_after_forward`) appear alongside wildcard `unit="*"` release rules or when cited Python lines contain out-of-place tensor arithmetic/casts (`/`, `*`, `+`, `.to()`, `.float()`, `.cat()`, `.clone()`). Check `release_impact` for delayed releases that increase the steady peak by at least 5%. These trials do not test releasing a callback-held tensor earlier. Use explicit joint alternatives for that comparison. This is not a semantic proof. Never rebind just to make a failure disappear.
- `unknown` marks an incomplete program entry. Supply a reviewed claim or an explicit fallback with a reason before execution.
- `assumed` requires a nonempty `note`. Record the behavior used and why it remains unverified. The engine reports the assumption automatically.

For phase-specific citations, keep explicit named `release` and `publish` calls in source order. Cite the relevant operations in that phase. Schedule-level evidence may span phases. A uniquely resolved, unconditional helper containing only a single release can be checked directly. More complex ownership transfers need independent review. Never change the original implementation to satisfy the checker.

Use a release in `final_callback` if a handle is still live there. If the name disappears during pre/post backward but a callback keeps the storage alive, attach `"until":"final_callback"` to that backward release. Check any warning about implicit retention. The trainer's `see_phase` entry points to a site already handled by a phase. Inspect the call paths before adding another allocation.

### Follow temporary storage through helpers

Supply the original entry point to `extract-facts`. The tool also indexes locally resolvable imports under the evidence root. Add missing implementations with `--source` and reuse `--facts` throughout. Both presets and custom programs report `source_analysis` including entry coverage, unresolved calls, possible allocations, lifetime clues and guards. Traversal follows uniquely indexed Python definitions, module-level imports and aliases, and direct methods on `self` or `cls`. The limit per phase is six hops and 100 distinct functions. A function reached several ways is expanded once. Check each guard against the active process group and verify dynamic dispatch, patches and native code separately.

The audit flags an unreviewed binary expression or recognized producer inside `dst.copy_(...)`. For a shape-preserving temporary in `dst.copy_(src / divisor)`, place the following event after both handles become live and before either is released. Copy the exact `site` from the report. Its suffix records a one-based line and zero-based byte column. Select only units on which the branch executes.

```json
{"action":"copy_temp","site":"runtime/collectives.py:42:8","unit":"group.*","source":"packed","target":"dst","dtype":"fp32"}
```

The engine derives element count from live source storage and multiplies by the reviewed result dtype width. It requires an equal element count in the destination. The temporary is freed at the consuming copy. A rule that never runs fails. Keep the original input and output releases separate. For broadcasting, fused operations, multiple results or longer lifetimes, model the actual events explicitly and explain the alternate handling. Check for aliasing and avoid double counting.

For an inactive branch or a site handled elsewhere, provide a reason in that phase's evidence, e.g. `"excluded_temporaries":{"runtime/collectives.py:42:8":"All groups have four members. The local-only branch requires one."}`. Verify the actual local group sizes and link any alternative events in the explanation. Review the revised program and bind again. Exclusions remain visible. Unresolved sites remain visible as omitted allocations. Other out-of-place expressions remain review hints.

## 2. Translate events

Use every phase in the template, including empty lists. Rules repeat per wrap unit. Inspect the [synthetic trainer](../examples/demo_trainer.py) beside its [plan](../examples/demo_plan.json) and [program](../examples/demo_framework.json). Do not copy its timing into a real trainer.

| Phase | What to verify and express |
|---|---|
| `prefetch_forward`, `prefetch_backward` | What is allocated before use? Set the respective window depth in the plan. Startup units may not have been prefetched. |
| `pre_forward`, `pre_backward` | Local transfer, gather, wait, copy-out, aliasing, release and exactly one active weight `bind`. Bind `none` only if the computation needs no weight storage. |
| `post_forward` | Release or retain the active weights; retained names remain available in backward. |
| `post_backward` | Weight release, gradient packing, collective inputs and outputs, precision conversions, accumulation or host transfer. `full_grad` is injected for completed gradients, not on earlier uses of a tied unit. |
| `final_callback` | End of each backward, in first-touch unit order. Use `when: "last_micro"` to delay finalization. Model synchronization explicitly. |
| `before_optimizer`, `after_optimizer` | Extra live buffers around the configured optimizer; `after_optimizer` precedes zero-grad. All program-owned storage must be released or published by step end. |

Each event has `action` and the fields below. Optional `label` sets the event name prefix. `unit` is a case-sensitive glob over wrap names. `when` may be `has_grad`, `no_grad`, `final_use`, `reused`, `first_micro` or `last_micro`. `if_live` / `if_absent` take a non-empty storage name string (e.g. `"comm"` or `"@rs_input"`) to test program storage at that point. Conditions combine by AND. `has_grad` refers to phase entry. Names are local to the unit; `@name` is shared across units. Use distinct names for distinct storage.

| Action | Required fields | Meaning |
|---|---|---|
| `allocate` | `name`, `bytes`, `category`, `dtype` | Allocate new device storage. No implicit allocation for copies. |
| `copy` | `source`, `target` | Read both live handles, e.g. packing or a dtype conversion. This models lifetime, not data movement time. |
| `copy_temp` | `source`, `target`, `dtype`, `site` | Materialize a temporary of the indicated result dtype and consume it in the copy. |
| `alias` | `name`, `source` | Reference the same storage; only the last release frees bytes. |
| `cast` | `name`, `source`, `dtype` | Same-device conversion of every source block. Equal dtype shares storage. A different dtype allocates the converted elements. |
| `clone` | `name`, `source` | Allocate a distinct full copy in the source dtype. Release it separately. |
| `launch` | `name`, `source`, `target` | Start a collective using live input and output storage. For an in-place operation use the same storage for both. The request retains both until joined. |
| `join` | `name` | Complete the named request before consuming the result or entering the optimizer. Dropping storage names alone cannot finish a collective. |
| `bind` | `name` | Select active storage for the upcoming block: `resident`, an allocated name or `none`. |
| `wait` | `name` | Record a synchronization dependency. Follow with `release` if the reference ends here. |
| `release` | `name`, optional `until` | Drop a live handle. Retain its storage through `phase_end` or, during pre/post backward, `final_callback`. Other aliases can extend retention. `resident` cannot be released. |
| `publish` | `name` | Transfer exclusive ownership of a local gradient to the optimizer; accumulate into existing gradients on subsequent microbatches. |

`dtype` can use `compute`, `weight`, `reduce`, `grad` or a concrete supported dtype. Typical categories: `comm_buffer`, `gathered_weight`, `grad_shard`, `gradient`, `staging`, `workspace`, `optimizer_temp`. `bytes` accepts positive integers or integer expressions (`+ - * //`, parentheses) over `weight_bytes` (full compute weight), `local_weight_bytes`, `compute_shard_bytes`, `full_grad_bytes`, `grad_shard_bytes`, `reduce_bytes`, `reduce_shard_bytes`, `world_size`, `fsdp_size`, `step`, `microbatch`. Never use a measured residual as a size.

Account for every injected `full_grad`, even with `zero_grad(set_to_none=True)`. If the optimizer consumes the original replicated gradient, use `{"action":"publish","name":"full_grad","when":"has_grad"}`. If a replacement shard is published, release the old full gradient when the source actually drops it. A `wait` or `copy` does not transfer ownership.

Example: to release the previous communication buffer **after** starting a new one, allocate `next`, then wait on and release `@previous` with `if_live`, alias `@previous` to `next`, and drop `next` once it is no longer needed. Drain the last `@previous` at the callback. This changes the overlap without changing engine code.

### Gradient ownership and ordering

For persistent main gradients and FP32 master parameters, inspect `framework_profile.audit.optimizer_source`. A unique indexed `_copy_model_grads_to_main_grads` path ending in a recognized FP32 cast can supply missing optimizer events or replace a simple assumed FP32 gradient allocation and release. The original program is preserved. Check the active branch, original events, generated events and `applied` flag. Reviewed programs, ambiguous paths and unrelated allocations retain their supplied behavior. Use the `restore_optimizer_events` sensitivity trial to quantify the effect of the original rules.

Check `source_analysis.reference_paths[].storage_effects` against the active branch. Follow a returned view or basic slice to its backing allocation. A same-device `.float()` on FP32 main gradients can share storage. Verify layout for `.contiguous()`, device moves, copies, and patched calls. Use `cast` on `main_grad` for a whole persistent gradient. For a converted shard, allocate only the converted local elements. For a shard view, retain the backing storage. Check `release_impact` for `reuse_main_grad` when an explicit FP32 gradient allocation could duplicate an existing buffer. This trial leaves the supplied program intact.

For the FSDP1 preset use one wrap unit per flat handle in flattening order. For replicated persistent gradients, set `grad_bucket_elements` to the verified threshold in elements, `grad_bucket_alignment` to the bucket multiple in elements and `overlap_grad_reduce` to the active scheduling choice. Verify reverse parameter order and inspect `storage_layouts` in the static ledger. Check local optimizer ownership, alignment and padding on each rank. For a custom program, declare collective timing explicitly. Use `if_live` with a request name for conditional joins. The simpler `wait` event on storage does not join a request.

## 3. Validate and report

```bash
python scripts/predict_memory.py check-framework --plan examples/demo_plan.json \
  --framework-spec examples/demo_framework.json
python scripts/predict_memory.py extract-facts --evidence-root examples --config demo_train_args.json \
  --source demo_trainer.py --out ../../outputs/my-run/demo-facts.json
python scripts/predict_memory.py predict --model-graph examples/qwen25_0.5b_graph.json \
  --evidence-root examples --facts ../../outputs/my-run/demo-facts.json \
  --plan examples/demo_plan.json --framework-spec examples/demo_framework.json --out ../../outputs/my-run/demo-output
```

`check-framework` checks syntax and provenance. `predict` also executes the event sequence, catches invalid reads, duplicate ownership and leaks, and seals the program in the summary. Inspect the peak's live storage, nearby release events and all assumptions and coverage gaps before reporting. A reviewed `FrameworkSpec` owns the schedule. Combining it with legacy `RuntimeSpec` collective flags (`release_backward_ag_after_copy`, `defer_dp_allreduce_to_root`, `custom_hooks`) is rejected.

## Inspect the selected execution rules

For PyTorch FSDP1, supply the active trainer mode and matching framework sources. Inspect `flat_handle`, the child path, root ownership and `storage_layouts` before using the estimate. Check parameter registration order against the actual model. Labels that describe storage sharding alone do not identify the trainer.

For DeepSpeed, inspect the active ZeRO stage, `contiguous_gradients`, `overlap_comm`, the communication precision and the bucket size in elements. Check `zero_bucket` for the selected lifetime and copies. Avoid adding the same allocation through a custom hook. For Megatron Core and MindSpeed, inspect `gradient_layout` and verify bucket geometry and final synchronization separately from main-gradient precision. Review the selected runtime when using an overlay or a bound event program.

`nearest_workspace` identifies the unmatched workspace event requiring the least additional live storage to exceed the modeled peak. `additional_bytes_to_exceed` is a sensitivity threshold. Use `peak_impact` to inspect other sites, including less frequent large operators. Obtain the actual allocation from source or a matching independent workspace record before including it in a prediction.

For a preset, supply the actual training entry, package initializer, patch installer, selected methods, registration helpers and environment profile. Keep the graph in model execution order. Preserve separate module boundaries when an output is consumed by a loss outside the wrapped module.

Read `framework_profile.audit.execution_rules` in the prediction summary. `layers` records version and source dependencies, `owners` identifies the layer responsible for each field, and `rules` contains the effective choices. Check the active backend, the forward and backward `targets`, and `reduce_input`. A prefetch can target a module whose forward already ran. Verify that the corresponding communication storage survives until its next consumer. Inspect both gradient synchronization and the last-backward flag during accumulation.

The FSDP2 analyzer recognizes literal prefetch lists, selected wrapper registration patterns and guarded reduction-state waits. Dynamic registration, an unsupported patch branch or missing source requires review. Inspect `lifecycle_pending`, `assumptions`, `release_impact` and `review_queue`. Verify the launcher's environment overrides and any model-defined registration methods. Supply a reviewed event program for unsupported lifetimes.

Scope: ordered block boundaries, a bounded lookahead, `1f1b` / `fill_drain` pipeline schedules (when per-microbatch buffers are released or guarded across in-flight microbatches), and existing static placement, checkpoint, optimizer and graph primitives. No automatic discovery of kernel allocations, host RAM peaks, arbitrary mid-op callbacks or stream timing. Describe missing semantics instead of forcing a fit.
