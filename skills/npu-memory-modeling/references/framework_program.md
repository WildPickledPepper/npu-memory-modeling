# Modeling an unfamiliar trainer

The agent reads the target implementation. The engine interprets storage events, not Python. A matching framework name, a similar model, or a previous measured peak is not evidence. Keep all inputs and outputs local when inspecting private sources.

## 1. Build and audit a program

Work from the Skill directory. Check the actual launch command, resolved configuration, framework version/commit, installed patches, wrap boundaries and execution mode. Trace calls from the trainer to the active implementations, including overrides. Use `inspect-source` for model/trainer facts. Construct a `TrainingPlan` with `framework_profile: "custom"` and explicit topology, precision, prefetch depths, offload and optimizer. Use `runtime_spec` for the static placement rules and persistent buffers. Check `static` before proceeding.

```bash
python scripts/predict_memory.py inspect-framework --plan plan.json \
  --evidence-root <root> --source trainer.py --source runtime/collectives.py \
  --source resolved_config.json --facts facts.json --out draft.json
# Complete draft.json and independently review the active branches before binding.
python scripts/predict_memory.py bind-review --plan plan.json --facts facts.json \
  --evidence-root <root> --framework-spec draft.json --confirm-reviewed --out framework.json
python scripts/predict_memory.py check-framework --plan plan.json \
  --evidence-root <root> --facts facts.json --framework-spec framework.json
python scripts/predict_memory.py predict --plan plan.json --model-graph graph.json \
  --evidence-root <root> --facts facts.json --framework-spec framework.json --require-evidence --out prediction
```

Use the same `--runtime-spec` overlay in all commands if using one. Paths passed to `--source` are relative to the evidence root. Inspect creates a **new** file, never overwrites work, indexes Python definitions without imports, and marks every question `unknown`. Complete it before running the other two commands. When inputs change, inspect again into a new file and re-evaluate affected choices; never just refresh hashes.

Fill `framework`, `version`, and every evidence entry, including why an empty phase does nothing. Example:

```json
{"status":"source_verified","file":"trainer.py","lines":[20,27],"note":"The active wrapper releases the packed output immediately after copying weights."}
```

- `source_verified` (Python) or `config_verified` (JSON): reference an indexed file and inclusive 1-based line range. Each review digest binds the note, evidence, version, resolved plan, files and ordered phase events. Review again after any change. The checker also tests explicit version constants, simple named release/publish sequences, and directly cited config fields. This is not a semantic proof. Never rebind just to make a failure disappear.
- `unknown`: stop; ask for the missing code or setting. `--allow-assumptions` does not bypass this.
- `assumed`: provide a nonempty `note`. Only with permission to estimate, use `--allow-assumptions` on both check and predict. Prediction also needs [facts and a source lookup](fact_pipeline.md). Label the assumption and compare triggers, not just totals.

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

Each event has `action` and the fields below. Optional `label` sets the event name prefix. `unit` is a case-sensitive glob over wrap names. `when` may be `has_grad`, `no_grad`, `final_use`, `reused`, `first_micro` or `last_micro`. `if_live` / `if_absent` test program storage at that point. Conditions combine by AND. `has_grad` refers to phase entry. Names are local to the unit; `@name` is shared across units. Use distinct names for distinct storage.

| Action | Required fields | Meaning |
|---|---|---|
| `allocate` | `name`, `bytes`, `category`, `dtype` | Allocate new device storage. No implicit allocation for copies. |
| `copy` | `source`, `target` | Read both live handles, e.g. packing or a dtype conversion. This models lifetime, not data movement time. |
| `alias` | `name`, `source` | Reference the same storage; only the last release frees bytes. |
| `bind` | `name` | Select active storage for the upcoming block: `resident`, an allocated name or `none`. |
| `wait` | `name` | Record a synchronization dependency. Follow with `release` if the reference ends here. |
| `release` | `name` | Drop a live handle. `resident` cannot be released. |
| `publish` | `name` | Transfer exclusive ownership of a local gradient to the optimizer; accumulate into existing gradients on subsequent microbatches. |

`dtype` can use `compute`, `weight`, `reduce`, `grad` or a concrete supported dtype. Typical categories: `comm_buffer`, `gathered_weight`, `grad_shard`, `gradient`, `staging`, `workspace`, `optimizer_temp`. `bytes` accepts positive integers or integer expressions (`+ - * //`, parentheses) over `weight_bytes` (full compute weight), `local_weight_bytes`, `compute_shard_bytes`, `full_grad_bytes`, `grad_shard_bytes`, `reduce_bytes`, `reduce_shard_bytes`, `world_size`, `fsdp_size`, `step`, `microbatch`. Never use a measured residual as a size.

Account for every injected `full_grad`, even with `zero_grad(set_to_none=True)`. If the optimizer consumes the original replicated gradient, use `{"action":"publish","name":"full_grad","when":"has_grad"}`. If a replacement shard is published, release the old full gradient when the source actually drops it. A `wait` or `copy` does not transfer ownership.

Example: to release the previous communication buffer **after** starting a new one, allocate `next`, then wait on and release `@previous` with `if_live`, alias `@previous` to `next`, and drop `next` once it is no longer needed. Drain the last `@previous` at the callback. This changes the overlap without changing engine code.

## 3. Validate and report

```bash
python scripts/predict_memory.py check-framework --plan examples/demo_plan.json \
  --framework-spec examples/demo_framework.json
python scripts/predict_memory.py extract-facts --evidence-root examples --config demo_train_args.json \
  --source demo_trainer.py --out demo-facts.json
python scripts/predict_memory.py predict --model-graph examples/qwen25_0.5b_graph.json \
  --evidence-root examples --facts demo-facts.json \
  --plan examples/demo_plan.json --framework-spec examples/demo_framework.json --out demo-output
```

`check-framework` checks syntax and provenance; `predict` also executes the event sequence, catches invalid reads, duplicate ownership and leaks, and seals the program in the summary. Inspect the peak's live storage, nearby release events and the resolved audit mode before reporting. A named preset runs its own legacy schedule. In program mode event order, not legacy collective flags, determines retention.

Scope: ordered block boundaries, a bounded lookahead and existing static placement, checkpoint, optimizer and graph primitives. No automatic discovery of kernel allocations, host RAM peaks, arbitrary mid-op callbacks, overlapping pipeline microbatches or stream timing. Describe missing semantics instead of forcing a fit.
