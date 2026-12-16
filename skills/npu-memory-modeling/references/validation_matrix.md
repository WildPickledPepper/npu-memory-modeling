# Cross-Architecture Validation Matrix (Zero-Calibration)

All predictions below run **completely offline** using exact tensor shapes, dtypes, and framework execution semantics with zero empirical curve fitting.

## 1. Qwen4 Hybrid-MoE (Ascend 910B2, 4 Devices, 7 Measured Scenarios)

Effective model: 40L Qwen4-MoE (64 experts resolved via AST inspection, `hc_count=4`, 30 linear GDN + 10 full QSA + 27L ViT). Benchmark command: `python ./scripts/predict_memory.py benchmark --out outputs/qwen4-benchmark`.

- **Peak Location Matches**: **7 / 7** (`100%`)
- **Peak Allocated MAPE**: **0.99%** (Max Abs Error: **2.41%**)

| Case | Setup Highlights | Pred Base (GiB) | Pred Peak (GiB) | Meas Peak (GiB) | Rel Err | Peak Location Match |
|---|---|---:|---:|---:|---:|---|
| `S1` | FSDP=4, Offload, Raw CE | 0.015 | 9.014 | 9.073 | -0.65% | `log_softmax.backward` |
| `S2` | Fine-grained MoE + `prefetch=1` | 0.015 | 9.961 | 10.020 | -0.58% | `log_softmax.backward` |
| `S3` | HSDP 2x2 + Offload | 0.015 | 23.890 | 24.480 | -2.41% | `fsdp.reduce_scatter.embedding` |
| `S4` | EP=4 All-to-All + FSDP=4 Offload | 0.015 | 9.014 | 9.073 | -0.65% | `log_softmax.backward` |
| `S5` | Seq 4096 + CCE + ActOffload | 0.015 | 6.085 | 6.153 | -1.10% | `layer.37.mlp.backward` |
| `S6` | `mbs=2, grad_accum=4` + CCE | 0.015 | 8.413 | 8.289 | +1.50% | `chunked_cce.backward` |
| `S7b` | Pure NPU 40L Full AdamW (6 B/p) + CCE | 15.790 | 24.710 | 24.722 | -0.05% | `layer.0.mlp.backward` (Base `-0.09%`) |

## 2. Held-Out Dense Causal LM Suite (Ascend 910B2, 6 Models / 12 Cases)

Protocol: BF16 `torch_npu 2.10` / `transformers 5.19`, eager attention, raw FP32 CE (`del logits` before backward), AdamW `foreach=True`, single-card & 4-card FSDP2 (with/without CPU offload). Benchmark command: `python ./scripts/predict_memory.py benchmark-heldout --out outputs/heldout-dense-benchmark`.

- **Parameter Count Match**: **6 / 6** exact to the element
- **Snapshot Trigger Stack Hits**: **12 / 12** (Counter Phase Hits: `11 / 12`)
- **Overall MAPE**: **1.12%** (vs prior serial baseline `6.28%`)

| Subset | Cases | `mempred` MAPE | Highlight |
|---|---:|---:|---|
| Single-Card (`a1..d2`) | 8 | **1.13%** | Hits `SoftmaxBackward0` on `c2` SmolLM2 (`-1.73%`), `a2`/`b2` within `0.4%` |
| 4-Card Pure-NPU FSDP2 (`e1, f1`) | 2 | **0.11%** | `e1` Qwen2.5-7B (`+0.22%` @ `fsdp.foreach_reduce`), `f1` Mistral-7B (`-0.00%`) |
| 4-Card Offload FSDP2 (`e2, f2`) | 2 | **2.09%** | `e2` (`-2.88%` @ `fsdp.foreach_reduce`), `f2` (`-1.30%` @ `softmax.backward`) |

## 3. Public Snapshot Benchmarks (`benchmarks/run_public_snapshots.py`)

- **Ascend ResNet50 NPU Snapshot**: Init `89.96 MiB` (`0.00%`), Global Peak `449.66 MiB` (`0.00%` @ `adam._foreach_sqrt:fc.bias`).
- **CUDA 4L Transformer (`kapilsh/memory_viz`)**: Matches backward peak location (`layer.3.mlp.backward`); constant negative offset matches unmodeled persistent cuBLAS workspace (`~16.25 MiB`).
