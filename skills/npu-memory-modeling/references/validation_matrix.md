# Cross-Architecture Validation Matrix (`mempred` v2 — Zero Empirical Constants)

**Source fact checks (2026-12-16):** the six previously sealed ZeRO configurations conflict with the FP32 master selector extracted from the DeepSpeed 0.20.3 runtime. The two FSDPTurbo source snapshots both report `0.1.0`, but the `dp_fsdp` flatten expressions differ for a replica count of one. These are source/plan checks, not new blind accuracy measurements. `tests/test_fact_pipeline.py` also injects a stale review, an unrelated citation, a changed version and a moved release.

**FrameworkSpec verification:** `tests/test_framework_program.py` uses a synthetic trainer, not device measurements. On one unchanged projection graph, releasing packed weights at copy-out versus retaining both buffers through reduction moves the predicted peak from projection backward to reduction. Tests also check alias storage, missing or stale evidence and invalid releases. This verifies program execution, not independent accuracy on a new trainer.

**Blind component check:** [Horovod, MMCV and FairScale](../../../experiments/2026-12-16-framework-blind/README.md) — six sealed programs, two CPU/Gloo ranks, two steps. Post-backward increments matched exactly. A follow-up using the original sealed predictions measured whole-step tensor storage (0.07818% MAPE, 24/24 stage matches, 0/24 byte-exact). These are CPU observations of a small harness, not accelerator allocator peaks.

All predictions below run **completely offline** using the model-agnostic `ModelGraphSpec` IR + ATen operator primitives (`src/mempred/ops.py`) and version-pinned framework runtimes (`src/mempred/frameworks/`), with **zero empirical multipliers, zero measured residual constants (`base_runtime_bytes = 0`), and zero snapshot-fitted workarounds**.

## 1. Held-Out Open-Source Dense Causal LM Suite (Ascend 910B2, 6 Models / 12 Cases)

Protocol: `pytorch_2.10_fsdp2` / `pytorch_2.x_single` (`transformers 5.19` BF16, eager attention, raw FP32 cross-entropy with `del logits`, `AdamW(foreach=True)`, single-card & 4-card FSDP2 with/without `CPUOffloadPolicy`). Benchmark command: `python ./scripts/predict_memory.py benchmark-heldout --out outputs/heldout-dense-benchmark`.

- **Parameter Count Match**: **6 / 6** exact to the element
- **Post-inspection regression, not a fresh blind test**: per-device `allocated` MAPE **0.81%** (max absolute error **2.09%**). Compare the predicted steady peak with the step-3 counter, not the snapshot maximum.
- **Snapshot operator hits**: **12 / 12**; **counter phase hits**: **11 / 12**. `e1` peaks in optimizer by counter but in backward by snapshot. Matching the cast requires `foreach_reduce.*.to_dtype`, not just any reduction allocation.

| Subset | Cases | `mempred` v2 MAPE | Highlight |
|---|---:|---:|---|
| Single-Card (`a1..d2`) | 8 | **1.14%** | `c2` SmolLM2 hits `SoftmaxBackward0` (`-1.69%`), `b1`/`b2` within `0.18%` |
| 4-Card Pure-NPU FSDP2 (`e1, f1`) | 2 | **0.19%** | `e1` Qwen2.5-7B (`−0.38%`), `f1` Mistral-7B (`−0.00%`) |
| 4-Card Offload FSDP2 (`e2, f2`) | 2 | **0.12%** | `e2` (`−0.11%`), `f2` Mistral-7B Softmax backward (`−0.13%`) |

PyTorch 2.10.0 / torch_npu 2.10.0.post7, ranks 0–3 on devices 4–7. In the `e1` (sequence 512) and `e2` (sequence 1024) snapshots, the trigger is `_to_dtype_if_needed` in `foreach_reduce`. Module attribution uses event order, not the stack alone: `e1` follows Embedding backward at the last reduction, while `e2` follows output projection backward at the first reduction. At `e2` rank 0's cast, the live blocks include a 1,039.5 MiB full-gradient-sized allocation, 2,079 MiB FP32 reduction input, 519.75 MiB FP32 output and 259.875 MiB BF16 cast result. The latter is allocated before device-to-host transfer. The full-gradient-sized block has no identifying frame; its role is inferred.

## 2. Public Non-Transformer & Synthetic Snapshots (`benchmarks/run_public_snapshots.py`)

- **Ascend ResNet50 (`examples/resnet50_graph.json`, `pytorch_2.x_single`)**:
  - Init `89.96 MiB` (`94,326,992` B, `0.00%`), Global Cold Peak **`449.66 MiB`** (`0.00%` @ `adam._foreach_sqrt:fc.bias`), Steady `269.47 MiB`.
- **4L Transformer (`configs/models/transformer_4l_demo.json`, `pytorch_2.x_single`)**:
  - Evaluates via generic `layer_norm` + `flash_attention` + `gelu` + `square_mean_loss`; strict conservation and `backward` peak location (`290.79 MiB`).

## 3. Non-Public / Missing-Source Models

- Models whose custom operators or config overrides are not backed by public `modeling_*.py` source (e.g. `benchmarks/run_qwen4_benchmark.py` without `modeling_qwen4_moe.py`) are marked `REQUIRES_MODEL_SOURCE` / `unknown_items` rather than approximated with snapshot-fitted constants.

## 4. Multi-Framework & Multi-Parallelism Local Sampling Sweep (121 Core Cases / 319 Rank-Runs)

Evaluated offline (0 calibration, 0 crashes) with composable `RuntimeSpec` rules and engine fixes:

- **Core Suite (`heldout`, `extended/*`, `parallel/*`, `mindspeed/*`)**: **121 cases / 319 rank-runs**, **0 crashes**, Non-Offload `BaseMAPE` = **`2.41%`** (Offload max abs base delta <= `1.38 KiB`), Overall `PeakMAPE` = **`5.21%`**.
- **By Suite**:
  - `heldout` (12 cases / 24 ranks): `BaseMAPE 0.58%`, `PeakMAPE 0.89%` (`19/24 <= 2%`)
  - `extended/dense` (16 cases): `BaseMAPE 0.32%`, `PeakMAPE 0.37%` (`16/16 <= 2%`)
  - `extended/paired` (16 cases): `BaseMAPE 0.43%`, `PeakMAPE 0.37%` (`16/16 <= 2%`)
  - `extended/small` (7 cases): `BaseMAPE 0.30%`, `PeakMAPE 0.27%` (`7/7 <= 2%`)
  - `extended/extra` (4 cases): `BaseMAPE 0.25%`, `PeakMAPE 0.22%` (`4/4 <= 2%`)
  - `extended/big2` (5 cases / 20 ranks): `BaseMAPE 0.11%`, `PeakMAPE 2.73%`
  - `extended/large` (5 cases / 20 ranks): `BaseMAPE 0.16%`, `PeakMAPE 7.46%`
  - `extended/run` (9 cases / 24 ranks): `BaseMAPE 20.09%`, `PeakMAPE 6.68%`
  - `parallel/mix` (5 cases / 20 ranks): `BaseMAPE 2.29%`, `PeakMAPE 1.91%`
  - `parallel/zero` (6 cases / 24 ranks): `BaseMAPE 0.03%`, **`PeakMAPE 0.31%` (`24/24 <= 2%`)**
- **By Distributed Mode (`parallel/*` + `mindspeed/*`)**:

| Mode / Case Group | Rank-Runs | Non-Offload `BaseMAPE` | `PeakMAPE` | Within 2% |
|---|---:|---:|---:|---:|
| `zero2` (`deepspeed_zero2`) | 8 | 0.03% | **0.03%** | 8/8 |
| `zero3` (`deepspeed_zero3` + `reduce_bucket`) | 8 | 0.04% | **0.04%** | 8/8 |
| `zero1` (`deepspeed_zero1`) | 8 | 0.03% | **0.87%** | 8/8 |
| `ddp` (`pytorch_2.x_ddp`) | 12 | 3.78% | **0.81%** | 11/12 |
| `accelerate` (`separate_param_grad_copy=true`) | 8 | 3.19% | **0.85%** | 8/8 |
| `tp4` (FFN-only partial `tp_rules`) | 8 | 1.09% | **1.31%** | 4/8 |
| `pp4` (`fill_drain` 4-stage P2P) | 4 | 1.96% | **1.88%** | 2/4 |
| `tp2_dp2` (FFN-only TP + DDP) | 8 | 3.65% | **2.54%** | 4/8 |
| `hybrid2` (`pytorch_2.10_fsdp2` HSDP) | 16 | 0.33% | **3.35%** | 4/16 |
| `grad1` (`custom:fsdp1_grad_op`) | 16 | 0.72% | **5.85%** | 4/16 |
| `noreshard2` (`reshard_after_forward=false`) | 8 | 3.02% | **6.79%** | 0/8 |
| `full2` (`pytorch_2.10_fsdp2`) | 16 | 1.53% | **5.34%** | 0/16 |
| `offload2` (`CPUOffloadPolicy`) | 8 | `<= 1.25 KiB` | 10.80% | 4/8 |
| `full1` (`custom:fsdp1_full`) | 16 | 0.73% | 14.67% | 0/16 |
| `mindspeed` (non-CP: `dp4`, `moe_ep1/2/4`, `tp2dp2`) | 20 | 0.27–1.29% | **1.45–3.46%** | — |
| `mindspeed` (`tp2pp2` & Ulysses CP: `cp1/2/4`, `ep2cp2`, `tp2cp2`) | 24 | 0.63–2.30% | 9.30–34.78% | — |

- **Known Open Gaps**:
  - Ulysses Context Parallelism (`cp1/cp2/cp4/ep2cp2/tp2cp2` in MindSpeed) and `FSDPTurbo` (`turbo`: 9 cases / 36 ranks, 0 crashes, `BaseMAPE 0.87%`, `PeakMAPE 21.94%` when evaluated without a dedicated `FSDPTurbo` `RuntimeSpec`) require custom `RuntimeSpec` sequence-chunk / async-init buffer rules from their runtime source.
  - Some NPU ACLNN ops (e.g. `embedding_dense_backward`) allocate FP32 internal workspaces depending on kernel dispatch; declare explicit `backward_accum_dtype` in op `attrs` rather than hardcoding heuristics.

## 5. Historical blind Agent Skill test (`ga1/ga2/ga4/ga8`, `Llama-3.1-8B-8L`, 16 Rank-Runs)

- **Blind sealed test** (independent DeepSeek agent writing `ModelGraphSpec` + `TrainingPlan` JSONs solely from `SKILL.md` & `references/`): exact `2,795,573,248` parameters (`698,893,312` local shard), `resident_steady_bytes = 3.9054 GiB` (`-0.03%` vs measured `3.9064 GiB`), initial sealed peaks `ga1: 8.7126 GiB (-10.29%)`, `ga2/4/8: 10.1863 GiB (+2.31%)`.
- **Root-cause fixes & re-verification** (using the blind Agent's `ModelGraphSpec`):
  - Fixing per-microbatch `_root_post_backward_final_callback` draining (`grad_sync_mode="every_microbatch"`) eliminates the leaked `fsdp.foreach_reduce.embedding` buffer across microbatches: `ga2/4/8` `step2:forward` drops from `9.2058 GiB` to **`7.2488 GiB`** (`-0.03%` vs measured `7.2511 GiB`) and peak triggers hit **`embedding.forward.backward`** across all 4 cases (`ga1` `-10.29%`, `ga2/4/8` `-10.04%` under pure ATen + `dual_buffer=true`).
  - With explicit backend kernel & buffer attributes (`all_gather_dual_buffer=false` + `embedding` `backward_accum_dtype="fp32"`): `ga1` predicts **`9.6911 GiB`** (vs `9.7117 GiB`, **`-0.21%`**) and `ga2/4/8` predict **`9.9357 GiB`** (vs `9.9563 GiB`, **`-0.21%`**), **`4/4` trigger hits** (`EmbeddingBackward0 -> embedding_dense_backward`).

## 6. Prefetch windows and single-replica shard retention (2026-12-16, historical `d2e0005`)

FSDPTurbo 0.1.0, torch 2.10.0+cpu, torch_npu 2.10.0.post7, transformers 5.2.0. Four shards, one replica. Compare logical device bytes against each rank's step-2 maximum `allocated` across forward, backward, optimizer and zero-grad. Rank and physical device are separate fields. Errors are `(prediction − measurement) / measurement`; MAPE averages absolute errors, not bytes.

TinyLlama-1.1B, 22 layers, batch 1, sequence 1024, checkpointing, BF16 weights/gradients/moments, FP32 reduction, foreach AdamW, no offload, dual AllGather buffers. `pf0/1/2` use matching forward/backward depths on whole layers; `fine` uses depth 1 with separate attention and MLP wraps. Rank 0 (device 4), GiB per device:

| Case | Original sealed | New window only | Window + retention | Measured | Retention error |
|---|---:|---:|---:|---:|---:|
| pf0 | 2.8086 | 2.8086 | 3.7310 | 3.8211 | −2.36% |
| pf1 | 3.0527 | 3.0527 | 3.9752 | 3.8211 | +4.03% |
| pf2 | 3.0527 | 3.2002 | 4.0816 | 3.8455 | +6.14% |
| fine | 2.8403 | 2.8403 | 3.7950 | 3.7059 | +2.40% |

Only the first prediction column was sealed before inspection (rank 0 MAPE 22.65%). Both reruns use the same graphs and plans; the last adds `{"defer_dp_allreduce_to_root":true}` to `runtime_spec`. Across ranks 0–3 (devices 4–7), post-hoc MAPE was 21.69% without retention and 3.73% with it. All 16 snapshots indicate `SoftmaxBackward0`, not a specific layer. The retention hypothesis does not reproduce the measured `pf0`/`pf1` tie and is not a verified framework preset.

Separate `turbo` diagnostic: 9 configurations × 4 ranks, same software and metric. Generic HF recipe (`build_hf_causal_lm_graph`, eager attention/experts, raw CE), sampled sequence length, checkpoint, EP and offload settings, `fwd_prefetch=bwd_prefetch=0` assumed. Without/with retention, MAPE was 16.69%/4.90%. This comparison is not a rerun of the historical protocol in §4. Six configurations differ by 7,168 parameter elements (Kimi +7,168; MiniMax −7,168); do not count them as validated. The three matching configurations (TinyLlama, Qwen3, Mixtral) had 2.43% MAPE with retention.
