# Fact-first workflow

Run from the Skill directory with a fresh output directory. No target Python is imported. Separate raw evidence from generated files. Commands refuse to overwrite fact, graph, review and sensitivity files.

## 1. Obtain inputs, not answers

Collect the resolved trainer JSON after overrides, the actual Python entry point, installed framework sources and patches, plus model config, input signatures and optional safetensors headers. Keep secrets and traces outside the evidence root. Do not read validation results until predictions are sealed. Inspect actual source before relying on a public tag. Never pass a broad protocol (e.g. "BF16 everywhere") across frameworks.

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
python scripts/predict_memory.py fetch-source --side framework --url <versioned-raw-url> --out evidence/fw
```

This writes `fw/lookup.json` and, on success, `fw/source.py`. Read it and pass `--source fw/source.py` to `extract-facts` under `--evidence-root evidence`. A failed request returns 1 with a receipt. Check alternate official paths before concluding a file is unavailable. Use a new folder per attempt. Repeat separately for model and backend. The prediction itself does not access the network.

**Estimates only.** If still unresolved and estimates are permitted, pass `--allow-assumptions --source-lookup lookup.json` with `--facts` and the same evidence root, not `--require-evidence`. Python equivalents: `allow_assumptions=True, source_lookup=lookup, facts=facts, evidence_root=root`. Index the actual training entry or resolved JSON (`--trainer` or `--config`); for nested inputs extract the real effective fields without filling missing defaults. Provide the other three sides as below, using real values and one of `receipt`, `file` (implementation indexed with `--source`), or `restriction` per side.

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
  --source optimizer.py --source parallel_state.py --out facts.json
```

Paths inside the evidence root are relative. Repeat `--source`. `--entry` selects one top-level function; without it only module-level statements are evaluated. `inspect-source` inventories other call sites, including inactive branches. Read `facts.json`:

- `locked`: unambiguous scalar training fields and their sources. These fill omitted fields **before** plan defaults. Conflicts fail, even for scenarios. Re-extraction verifies hashes and values on each use. Pass `--facts` and the same `--evidence-root` to subsequent commands.
- `derived` and `sites`: implementation-specific observations and locations, not proof of a branch being taken. For example, `dp_fsdp.flatten` uses a supplied `data_parallel_size`, never a guessed replica count. Trace the selected mesh to its consumer and the last reference to the reduction output.
- `questions`: unresolved decisions, keyed by a hash of the question and source set. Investigate these first. To record a resolution, add `"resolves": ["<question hash>"]` to the relevant reviewed evidence item in the framework program, citing a file also indexed by `extract-facts`. An answer cannot override a locked value. If still uncertain, leave the question open. Strict mode also requires critical scalar values to be extracted, not merely explained in notes.

`zero_grad()` does not imply `False`. Only use `--zero-grad-owner Optimizer` if you traced the actual defining class and supplied its code in `--source`. Explicit arguments override signature defaults. Unknown `**kwargs`, conditional branches and multiple matching owners require review.

For conventional ZeRO BF16, include `precision_config.py` and `base_optimizer.py`. The recognizer reads the two BF16 state flags and the guarded master-dtype selector. It only derives FP32 moments for the standard Adam/AdamW configuration, not an arbitrary optimizer supplied by a wrapper. Changed selectors, lower precision master states and custom offload require review. Verify optimizer state initialization and any overrides before declaring the implementation matched.

## 2. Lower a supported model region

```bash
python scripts/predict_memory.py extract-graph --model-source model.py \
  --signature signature.json --out graph.json
```

```json
{
  "class_name": "Net",
  "config": {"vocab": 32000, "width": 512, "depth": 8},
  "weight_dtype": "bf16",
  "inputs": {"ids": {"shape": [1, 128], "dtype": "int64", "pinned_for_step": true}}
}
```

This is a single wrap region, not an automatic inference of distributed boundaries. Supported syntax includes `nn.Embedding`, `nn.Linear`, `nn.ModuleList([nn.Linear(...) for _ in range(cfg.depth)])`, direct calls, residual additions, simple activations and `.square().mean()`. Source and signature hashes are recorded in manifest notes. The signature is caller input; verify it. An unsupported expression stops lowering with a line reference. Do not invent a loss, skip operations or assume that an output-only graph is a complete training step. Use the [manual mapping guide](source_to_graph_guide.md) for complex regions.

## 3. Review and rank remaining risk

Use the [framework workflow](framework_program.md). Inspect candidate rules for contrary code paths and override precedence. If another reviewer is available, have them check the raw implementation, not vote on guesses. `bind-review --confirm-reviewed` records that review; it is not an independent digital signature. Editing the note, evidence range, version or order of events invalidates the binding. Recheck legacy programs before migration.

```bash
python scripts/predict_memory.py sensitivity --model-graph graph.json \
  --plan plan.json --facts facts.json --evidence-root <root> \
  --framework-spec framework.json --out sensitivity.json
```

Automatic screening varies unlocked precision options and, for presets, gather settings. Use `--alternatives alternatives.json` for named alternatives, e.g. `[{"name":"FP32 moments","plan":{"moment_dtype":"fp32"}}]`. A `rules` object replaces **entire** named phases. Respect ownership and supply all dependent phase changes together. Each candidate uses the original baseline, not the preceding variant. The report orders trigger changes first, then absolute peak deltas. These are hypotheses, not confidence intervals or sealed predictions.

## 4. Strict example

```bash
python scripts/predict_memory.py extract-facts --evidence-root examples \
  --config demo_train_args.json --source demo_trainer.py --out facts.json
python scripts/predict_memory.py predict --evidence-root examples --facts facts.json \
  --model-graph examples/qwen25_0.5b_graph.json --plan examples/demo_plan.json \
  --framework-spec examples/demo_framework.json --require-evidence --out strict-demo
```

`--require-evidence` rejects presets, missing or mismatched implementation sources, unresolved questions, assumptions and missing critical facts: world/shard sizes, weight/compute precision and, for training, gradient/reduction precision, zeroing and optimizer; Adam also requires master/moment precision. Index each cited Python source under the same name. It does not prove accelerator kernel workspaces, nonlinear source semantics or runtime timing. Report those separately.
