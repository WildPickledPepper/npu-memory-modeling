# Fact-first workflow

Keep generated files outside the Skill. Create a fresh working directory such as `../../outputs/my-run` first. Substitute its path for that example throughout these commands.

Run from the Skill directory with a fresh output directory. No target Python is imported. Separate raw evidence from generated files. Commands refuse to overwrite fact, graph, review and sensitivity files.

## 1. Obtain inputs, not answers

Collect the resolved trainer JSON after overrides, the actual Python entry point, installed framework sources and patches, plus model config, input signatures and optional safetensors headers. If a referenced model `config.json` lacks keys implied by the trainer YAML/script (e.g. `vp_plan` or `model_name_or_path`), check the config/model directory for another matching config JSON before marking the case blocked. Keep secrets and traces outside the evidence root. Do not read validation results until predictions are sealed. Inspect actual source before relying on a public tag. Never pass a broad protocol (e.g. "BF16 everywhere") across frameworks.

### Source lookup checklist (before selecting a baseline or assuming a value)

| Side | Start with | If not supplied |
|---|---|---|
| Training entry and configuration | Launch command, resolved arguments, training loop, local wrappers and patches | Find the matching published entry if known. A public example cannot establish a private override. Identify the missing setting or file. |
| Model implementation | Model revision, config, weight headers, actual model class and imports | Follow the class to the matching Transformers `modeling_*.py`, model repository or trainer-specific replacement. Inspect forward and loss. |
| Framework implementation | Package version/build, commit, mesh, optimizer and sharding calls | Read the relevant PyTorch, DeepSpeed, Accelerate, FSDPTurbo, MindSpeed or Megatron implementation and dependencies. Follow defaults to the active branch and final buffer owner. |
| Backend and kernel | Device, torch_npu or GPU backend build, dispatch flags | Check the backend and operator source. If the actual kernel or workspace is not public, name the missing detail instead of guessing a constant. |

Check local files first. Unless restricted, resolve the official repository and release tag, then fetch the necessary files at an immutable revision into the workspace's evidence directory. For Git repositories `git ls-remote --tags <official-repository> <tag>` can resolve a candidate tag; verify the commit, including annotated tags. Read the files without installing or running target code. Reuse a checked revision across cases but verify each case's options. Do not send private inputs, paths or trace identifiers in network requests.

Record in the report: `side | file/symbol | required version | local or upstream revision and hash | lookup status | affected rule`. Separate `not supplied`, `not searched`, `network blocked`, `searched but not found`, `revision ambiguous`, `retrieved but active branch unconfirmed` and `matched`. A failed URL is not evidence that a project is closed source. Record attempted official locations and why the match failed. If two commits share a version but differ in behavior, keep them as separate candidates.

Only fall back after this check. A search provider failure is not a failed direct download. Resolve the actual release and path first. For a public Python file, use the CLI's separate direct HTTPS client (no code execution, redirects or certificate bypass). Use `https://raw.githubusercontent.com/OWNER/REPO/REV/PATH.py` or `https://raw.gitcode.com/OWNER/REPO/raw/REV/PATH.py`. For other hosts or languages, use Git or official release archives and record the checked revision. Do not send private data. A tag is a candidate; check the commit, wrapper and active branch.

```bash
python scripts/predict_memory.py fetch-source --side framework --url <versioned-raw-url> --out ../../outputs/my-run/evidence/fw
```

This writes `fw/lookup.json` and, on success, `fw/source.py`. Read it and pass `--source fw/source.py` to `extract-facts` under `--evidence-root ../../outputs/my-run/evidence`. A failed request returns 1 with a receipt. Check alternate official paths before concluding a file is unavailable. Use a new folder per attempt. Repeat separately for model and backend. The prediction itself does not access the network.

**Document lookup results.** Supply `--source-lookup ../../outputs/my-run/lookup.json` alongside training facts when available. The Python equivalents are `source_lookup=lookup, facts=facts, evidence_root=root`. Provide a local file, a lookup receipt or a genuine restriction per side, as below. Keep unresolved inputs and their fallback values visible.

```json
{
  "model": {"target":"model forward", "version":"<revision>", "file":"model.py", "impact":"<unresolved activation lifetime>"},
  "framework": {"target":"<actual wrapper and symbol>", "version":"<revision>", "receipt":"fw/lookup.json", "impact":"<unconfirmed buffer release and assumed schedule>"},
  "backend": {"target":"<backend kernel>", "version":"<build>", "receipt":"kernel/lookup.json", "impact":"<unconfirmed workspace>"}
}
```

`restriction` is only for an explicit `user_offline`, `network_policy` or confirmed `private_source` restriction. State its basis in `impact`; never infer it from the workspace boundary, a failed search, unknown version or missing file. Do not substitute a model receipt for the framework. Hashes check local consistency, not the truth of an asserted restriction, the completeness of a search or the active implementation. A successful fetch alone is **not** verification. Keep all lookup records and report each limitation.

```bash
python scripts/predict_memory.py extract-facts --evidence-root <root> \
  --config resolved.json --trainer trainer.py --entry train \
  --source optimizer.py --source parallel_state.py --out ../../outputs/my-run/facts.json
```

Paths inside the evidence root are relative. Repeat `--source`. `--entry` accepts either a top-level function (`train`) or a class method (`TrainEngine.train`); without it only module-level statements are evaluated. A trainer passed via `--trainer` is also indexed for citations. `inspect-source` inventories other call sites, including inactive branches. Read `facts.json`:

- `locked`: unambiguous scalar training fields and their sources. These fill omitted fields **before** plan defaults. Conflicts fail. Re-extraction verifies hashes and values on each use. Pass `--facts` and the same `--evidence-root` to subsequent commands.
- `derived` and `sites`: implementation-specific observations and locations, not proof of a branch being taken. Config knobs whose runtime semantics vary by framework version (`fwd_prefetch`, `bwd_prefetch`, `micro_batches_fill_drain`) are recorded under `derived` (`config:<key>`) rather than locked, so the audited framework source decides the actual behavior. When a resolved config also supplies CLI `args` with `--global-batch-size` / `--micro-batch-size`, `extract-facts` records `derived["cli:num_microbatches"]` and unlocks a conflicting `grad_accum_steps` with a review question. For example, `dp_fsdp.flatten` uses a supplied `data_parallel_size`, never a guessed replica count. When the plan omits accumulation and the batch and topology agree, the CLI uses the derived microbatch count and reports the assumption. Explicit choices are preserved. Trace the selected mesh to its consumer and the last reference to the reduction output.
- `questions` contains unresolved decisions keyed by hash. Add `"question_reviews": {"<hash>": {"file": "train.py", "lines": [18,23], "note": "The launcher enables this branch for all local ranks."}}` to the relevant evidence item. Each question needs its own answer. Include the indicated trainer line for line-specific questions. Index the file in both commands. Legacy `resolves` accepts one question without a trainer line. A review cannot override a locked value.

### Checking the original inputs

When supplied with an independent SHA-256 map, pass `--input-manifest manifests/sha256_manifest.json` to `extract-facts`. Its keys are evidence-root-relative paths with forward slashes. Include all fact inputs, including the model configuration and any external source added to the bundle. A modified or unlisted file fails. Without an independent map, hashes detect changes after extraction only. Keep the original inputs intact. Never create an edited config to resolve a missing fact. Refresh older fact reports and review their new question hashes before reuse.

Predictions compare conventional global graph dimensions `B/S/V/H` against `micro_batch_size/seq_len/vocab_size/hidden_size`. A top-level resolved setting takes precedence over the JSON at `model_config_path` under the evidence root. Missing matching dimension names appear in `audit.graph.unmatched`. The checkpoint check compares the global boolean with the presence of any checkpointed block. Check individual blocks and local shard dimensions separately.

For BF16/FP16 training, add the active backend file to `extract-facts --source` and provide embedding node attributes like the following. Replace the example with verified lines from the target version.

```json
{"backward_accum_dtype":"fp32","backward_accum_evidence":{"file":"backend/kernel.cpp","lines":[20,31],"value":"fp32"}}
```

Use `none` only with evidence that a separate accumulator is absent. Non-Python sources are indexed by hash. The tool checks the citation and the matching claim. The reviewer must still verify the implementation. An existing explicit `embedding_backward_accum_dtype` in the resolved contract supplies the graph default, as in the synthetic demo.

`zero_grad()` does not imply `False`. Only use `--zero-grad-owner Optimizer` if you traced the actual defining class and supplied its code in `--source`. Explicit arguments override signature defaults. Unknown `**kwargs`, conditional branches and multiple matching owners require review.

For conventional ZeRO BF16, include `precision_config.py` and `base_optimizer.py`. The recognizer reads the two BF16 state flags and the guarded master-dtype selector. It only derives FP32 moments for the standard Adam/AdamW configuration, not an arbitrary optimizer supplied by a wrapper. Changed selectors, lower precision master states and custom offload require review. Verify optimizer state initialization and any overrides before declaring the implementation matched.

## 2. Lower a supported model region

```bash
python scripts/predict_memory.py inspect-source --model-source model.py --model-config config.json \
  --out ../../outputs/my-run/model-review.json
python scripts/predict_memory.py extract-graph --model-source model.py --model-config config.json \
  --signature ../../outputs/my-run/signature.json --out ../../outputs/my-run/graph.json
```

```json
{
  "class_name": "Net",
  "weight_dtype": "bf16",
  "inputs": {"ids": {"shape": [1, 128], "dtype": "int64", "pinned_for_step": true}}
}
```

Use the original model JSON with `--model-config`. For a nested model pass the verified dotted path, e.g. `--config-section text_config`, to both commands. The trainer's `--config` has a separate role. A different copy in `signature.config` causes an error. Omit `class_name` only when a single top-level class defines both `__init__` and `forward`. For direct `predict` or `search` with these source arguments, also supply the actual `loss` in the signature (`square_mean_loss` or `cross_entropy`, plus `labels_shape` for the latter).

Start at `model_source.config_bindings`. Match its source and JSON hashes to the inputs. Inspect `fields` for JSON values and line references and `review` for unresolved reads or possible overrides. The scanner recognizes `cfg`, `config`, `self.cfg` and `self.config`. The scanner reads a uniquely matching imported `configuration_*.py` beside the model. For an external module pass its version-matched path via `--config-source`. Verify the source hash, class and `changes`. Compare raw JSON with `effective_value` from field defaults, alias mappings and initializer assignments. Inspect the trainer with `--train-script` for an explicit model type guard that forwards the JSON into a different imported configuration class. Verify any such override manually before lowering. Indirect dispatch, inherited settings and dynamic writes may require additional evidence.

- `layer_candidates` lists Linear and Embedding declarations. Check `guards`, `caller_line` and each entry in `variants`. A `multiple_shapes` declaration can serve different callers. Verify `conditional` and `unbound_config` before use. Check the source behind `inactive` and `different_config` before excluding a branch or modality. `bias_unknown` keeps an unresolved bias separate from the weight.
- `parameter_candidates` tracks explicit Parameter tensor factories such as empty, zeros or ones. Verify device, sharing, shape, expert placement and dtype before adding them to the manifest.
- `factory_candidates` records build_module calls. Megatron projection shapes represent logical matrices before TP and EP. Resolve actual module selection, expert count and rank placement from the selected specs. Check each `assumed_factory_config` against the resolved launcher flags.
- `parameter_inventory.parameters` maps expanded names to shape, dtype, shared owner and origin. Match each supported block to the source. Check inferred normalization, convolution and expert tensors and the selected modality. The direct layout covers only recognized declarations from one class. An empty or unresolved inventory requires review.
- For `inspect-source` with partial configuration overrides, pass the complete original JSON as `--base-model-config` and the actual override JSON as `--model-config`. Objects merge recursively, arrays replace arrays, and section selection follows the merge. Verify the base hash and changed keys. Use equivalent effective values when building the graph. Repeat `--module-source` for factory definitions split across files. Check `module_sources` and its review items.
- Use `--weight-dtype` for a verified construction dtype. Otherwise the tool checks trainer constructor keywords and then the config. Check any per-parameter dtype, later cast, or checkpoint policy separately. Record unresolved values and assumptions. Never count a tied alias as a second weight allocation.

A declaration may run zero or many times. Do not infer parameter counts by summing candidates. Check sharing, biases, buffers, repeats and custom operations separately.

Graph extraction covers one wrap region. Verify distributed boundaries separately. Config dimensions can use attribute access or literal keys such as `cfg["hidden"]`. Dynamic keys require review. Supported syntax includes `nn.Embedding`, `nn.Linear`, `nn.ModuleList([nn.Linear(...) for _ in range(cfg.depth)])`, direct calls, residual additions, simple activations and `.square().mean()`. Only statically resolved Boolean branches can be folded. Manifest notes record source, signature and supplied model JSON hashes, the section and folded branch decisions. The signature is caller input; verify it. An unsupported expression stops lowering with a line reference. Do not invent a loss, skip operations or assume that an output-only graph is a complete training step. Use the [manual mapping guide](source_to_graph_guide.md) for complex regions.

## 3. Review and rank remaining risk

Use the [framework workflow](framework_program.md). Inspect candidate rules for contrary code paths and override precedence. If another reviewer is available, have them check the raw implementation, not vote on guesses. `bind-review --confirm-reviewed` records that review; it is not an independent digital signature. Editing the note, evidence range, version or order of events invalidates the binding. Recheck legacy programs before migration.

```bash
python scripts/predict_memory.py sensitivity --model-graph ../../outputs/my-run/graph.json \
  --plan ../../outputs/my-run/plan.json --facts ../../outputs/my-run/facts.json --evidence-root <root> \
  --framework-spec ../../outputs/my-run/framework.json --out ../../outputs/my-run/sensitivity.json
```

Automatic screening varies unlocked precision options and, for presets, gather settings. Use `--alternatives ../../outputs/my-run/alternatives.json` for named alternatives, e.g. `[{"name":"FP32 moments","plan":{"moment_dtype":"fp32"}}]`. A `rules` object replaces **entire** named phases. Respect ownership and supply all dependent phase changes together. Each candidate uses the original baseline, not the preceding variant. The report orders trigger changes first, then absolute peak deltas. These are hypotheses, not confidence intervals or sealed predictions.

### Backend allocation review

Read `audit.peak_impact` for each event signature, the competing peak and the separate cold and steady deltas. Include hardware, CANN, torch_npu and the observed dispatch path in `plan.backend` or the resolved configuration. A wrapper without explicit cast code cannot settle the kernel implementation. Check the matching release and chip branch. See the [backend rules and boundaries](schema_and_fields.md#backend-allocations). Use `backend.workspaces` only for an independently sourced allocator-visible total with the exact signature. Record unresolved scratch separately. An unknown size has no established upper bound.

## 4. Worked example

```bash
python scripts/predict_memory.py extract-facts --evidence-root examples \
  --config demo_train_args.json --source demo_trainer.py --out ../../outputs/my-run/facts.json
python scripts/predict_memory.py predict --evidence-root examples --facts ../../outputs/my-run/facts.json \
  --model-graph examples/qwen25_0.5b_graph.json --plan examples/demo_plan.json \
  --framework-spec examples/demo_framework.json --out ../../outputs/my-run/demo-prediction
```

Inspect `framework_profile.audit`. Missing facts appear under `unverified_plan_values`. A conflicting verified fact, changed source or inconsistent event program remains an error. Review `review_queue` alongside coverage and the assumptions before using the peak.
