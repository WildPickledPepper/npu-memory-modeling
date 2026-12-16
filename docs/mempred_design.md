# `mempred` 显存预测框架设计文档

## 1. 总体思路：常驻静态 + 计算图内/图外瞬时动态

`mempred` 遵循 [显存建模主文档](显存建模.md) 的两阶段零标定解析建模原则，只读取开源模型的 `config.json`（及可选 `modeling_*.py` 源码 AST 与 `safetensors` 头文件元数据）与训练配置 `TrainingPlan`，在**不上卡、不执行模型代码、不依赖本地 PyTorch/CUDA/NPU 运行时**的纯离线条件下完成显存预测：

1. **确认输出字段与统计口径**（[schema.py](../src/mempred/schema.py)）：以逻辑活跃显存 `allocated`（字节）为核心对齐口径，输出静态七项账本（$Y_1 \sim Y_7$）、CPU 卸载账本、阶段峰值、冷启/稳态全局峰值大小与算子位置、峰值瞬时存活存储清单、`reserved` 分配器区间与未知项清单。
2. **统一模型与训练输入接口**（[config.py](../src/mempred/config.py)、[model_parser.py](../src/mempred/model_parser.py)、[safetensors_check.py](../src/mempred/safetensors_check.py)）：
   - `load_model_spec()` 解析开源模型 `config.json`（支持 `qwen2`、`qwen3`、`qwen3_moe`、`qwen4_moe`、`qwen3_5`、`deepseek_v2/v3/v4`、`llama`、`mistral`、`resnet`、`simple_transformer` 等），并保留精确注意力头数（含 GQA 头配对）；
   - `inspect_modeling_source()` 通过 Python `ast.parse` 静态扫描 `modeling_*.py`，自动识别源码中的隐式配置覆写（如 `num_experts = 64`、`ngram_vocab_size_base = 10000000 // 2`）以及算子特征（`RMSNorm` FP32 upcast、`grouped_matmul`、`chunk_gated_delta_rule`、Hyper-Connection）；
   - `verify_model_spec_against_safetensors()` 读取本地单文件或分片 `.safetensors` 仅 8 字节长度前缀与 JSON 头文件，在零权重加载下核对结构元素总量，杜绝配置漏解析。
3. **第一步静态常驻建模**（[static_model.py](../src/mempred/static_model.py)）：按张量存储去重、PP/TP/EP/FSDP2 分片（含 `coarse_layer` 与 MoE `fine_grained` `.experts`/`.non_expert` 分组）与 dim-0 补齐、量化分组、LoRA/局部冻结、优化器状态精度（`6 B/param` vs `12/14 B/param`）与 CPU 放置计算 $S_k = \sum_{j=1}^7 Y_{k,j}$。
4. **第二步计算图 + 图外运行时联合构图**（[graph.py](../src/mempred/graph.py)、[in_graph.py](../src/mempred/in_graph.py)、[off_graph.py](../src/mempred/off_graph.py)）：
   - **图内计算（in-graph）**：前向算子与反向自动微分（Reverse-Mode AD）激活、重计算、显式 Eager 注意力 `repeat_kv`/`scores`/`softmax`/`cast`/`value` 及其反向 `SoftmaxBackward0` 生命周期、拆分同层 `mlp.dw`/`attn.dw`/`experts.dw` 释放时序、Raw CE vs CCE Chunked Loss、调用方 logits 提前释放（`release_logits_before_backward`）、`RMSNorm` FP32 升维、`grouped_matmul` 反向转置缓冲；
   - **图外运行时（off-graph）**：FSDP2/HSDP 参数 `unshard`/双缓冲/预取、`post_backward` 先申请 `foreach_reduce`（`_to_dtype_if_needed`）再跨重计算单元释放上一单元异步 ReduceScatter 缓冲的真实流重叠周期、HSDP 跨卡组延迟同步与 `_root_post_backward_final_callback`、Activation Offload 滑动预取窗口、EP All-to-All、`AdamW` 冷启初始化与 `foreach_sqrt` 临时缓冲、`zero_grad`。
5. **事件扫描、密码学封存、安全快照回放与可视化**（[engine.py](../src/mempred/engine.py)、[report.py](../src/mempred/report.py)、[snapshot_replay.py](../src/mempred/snapshot_replay.py)、[visualize.py](../src/mempred/visualize.py)）：
   - 严格守恒检查（末尾回落至 $S_k$、峰值处存活块加和逐字节相等），输出 `prediction_summary.json`、按 `event_id` 排序的 `event_table.csv` / `event_table.md`、独立 HTML/SVG 曲线报告 `curve_report.html` 以及记录产物与源码 SHA-256 的封存清单 `seal.json`；
   - `replay_snapshot()` 通过白名单受限 `SafeSnapshotUnpickler` 离线安全解析真实昇腾/PyTorch 分配器快照（含 `workspace_snapshot` 与 `free_requested`/`free_completed` 事件追踪）。

## 2. 安装与使用方式（CLI）

仓库根目录配置了 [pyproject.toml](../pyproject.toml)（支持 `pytest` 自动发现 `src/`）；在未安装 editable 包的纯标准库环境下，通过 `PYTHONPATH=src` 或在仓库根目录直接调用即可运行：

```bash
pytest -v tests/

PYTHONPATH=src python -m mempred inspect-model --model-config configs/models/qwen4_35b_a3b_256e.json
PYTHONPATH=src python -m mempred static --model-config configs/models/qwen4_moe_64e.json --plan configs/plans/qwen4_s7b_npu_full_bf16_cce.json
PYTHONPATH=src python -m mempred predict --model-config configs/models/deepseek_v3_4l_demo.json --plan configs/plans/qwen4_s7b_npu_full_bf16_cce.json --out outputs/demo-deepseek-mla

python benchmarks/run_qwen4_benchmark.py --out outputs/qwen4-benchmark
python benchmarks/run_heldout_dense_benchmark.py --out outputs/heldout-dense-benchmark
```

## 3. 跨模型与跨并行策略实测对账结果（共 19 组 910B2 + 公开快照）

- **Qwen4 混合 MoE 7 组昇腾 910B2 实测场景（S1–S6, S7b）**：**7/7** 峰值位置全部命中，峰值 `allocated` 平均绝对误差 **0.99%**（最大绝对误差 **2.41%**），S7b 纯 NPU 静态基线误差 **-0.09%**（`15.790 GiB` vs `15.804 GiB`），S2 细粒度 `.experts`/`.non_expert` wrap 误差 **-0.58%**。
- **独立多模型 12 组昇腾 910B2 Held-Out 稠密场景（`Qwen2.5-0.5B/7B`、`Qwen3-0.6B`、`SmolLM2-360M`、`TinyLlama-1.1B`、`Mistral-7B-v0.3`）**：
  - 结构参数量与全部 6 个模型逐元素 **6/6** 一致，快照真实触发算子 **12/12** 全部命中，整体 `allocated` 平均绝对误差 **1.12%**（较仅覆盖串行语义的基准大幅改善）；
  - 单卡（8 组）：MAPE **1.13%**，`c2` 准确识别出 `SoftmaxBackward0` 峰值；
  - 四卡纯 NPU FSDP2（2 组）：MAPE **0.11%**（`e1` `+0.22%` 命中 `_to_dtype_if_needed`，`f1` `-0.00%` 命中 `adam._multi_tensor_adam`）；
  - 四卡 CPU Offload FSDP2（2 组）：MAPE **2.09%**（`e2` `-2.88%` 命中 `_to_dtype_if_needed`，`f2` `-1.30%` 命中 `SoftmaxBackward0`）。
- **公开快照对照**：Ascend ResNet50 初始化 `89.96 MiB`（`0.00%`）、`adam._foreach_sqrt` 全局峰值 `449.66 MiB`（`0.00%`）；kapilsh 4 层 Transformer 准确命中反向传播峰值（差额来自未建模的持久化 cuBLAS 工作区 `~16.25 MiB`）。
- **边界与待扩展项**：默认预测逻辑 `allocated` 字节；厂商库持久化 workspace（如 cuBLAS/CANN 上下文）需通过 `base_runtime_bytes` 显式注入；分配器碎片与段对齐（`reserved`）目前仅给出经验倍数区间 `[1.15, 1.45]`。
