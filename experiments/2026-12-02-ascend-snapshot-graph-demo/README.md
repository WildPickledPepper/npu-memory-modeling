# 昇腾 NPU 快照对照：纯离线静态计算图 + 存活分析 Demo

日期：2026-12-02。本实验不运行 NPU（也不依赖本地 PyTorch DLL），仅根据配置构建静态计算图（前向 + 反向 DAG + 优化器步骤），通过张量生命周期存活分析预测逐事件 `allocated` 显存曲线、峰值位置与峰值大小，并与昇腾官方仓库公开的真实 `torch_npu` 显存快照 `.pkl` 对照。

## 快照来源与本地路径（可直接拖入 MindStudio Insight 查看）

- 上游来源：[Ascend/msinsight - snapshot_1768383987920985470.pkl](https://github.com/Ascend/msinsight/blob/master/scripts/MemSnapDump/test/test-data/snapshot_1768383987920985470.pkl)
- 原始下载地址：`https://raw.githubusercontent.com/Ascend/msinsight/master/scripts/MemSnapDump/test/test-data/snapshot_1768383987920985470.pkl`
- 本地缓存路径（被 `.gitignore` 忽略，脚本会自动下载）：`.cache/ascend-snapshot/snapshot_1768383987920985470.pkl`（SHA256：`bf83ff68b529d9bd4152d4152b3197e88a6bd2ff8796c81d6709f82993260b5a`）
- 快照还原工作负载（见 [config.json](config.json)）：
  - 模型：`resnet50(num_classes=10)`，FP32（161 个可训练参数张量 `94,114,088 B`，159 个 BatchNorm 缓冲 `212,904 B`，合计 `94,326,992 B = 89.96 MiB`）
  - 输入与标签：`inputs=(1, 3, 244, 244)` FP32，`targets=(1, 10)` FP32
  - 损失与优化器：`CrossEntropyLoss` + `Adam(foreach=True)`（`_multi_tensor_adam`）+ `zero_grad(set_to_none=True)`，连续 3 个 Step

## 运行方式

在仓库根目录执行（仅需标准库 Python 3.11+）：

```bash
python experiments/2026-12-02-ascend-snapshot-graph-demo/graph_mem_demo.py
```

## 产物位置

- 配置文件：[config.json](config.json)
- 静态计算图与存活分析脚本：[graph_mem_demo.py](graph_mem_demo.py)
- 逐阶段对账 JSON：[comparison.json](../../evidence/2026-12-02-ascend-snapshot-graph-demo/comparison.json)
- 双曲线可视化对比 HTML（含内联 SVG）：[curve_comparison.html](../../evidence/2026-12-02-ascend-snapshot-graph-demo/curve_comparison.html)

## 结果摘要（Step 1，allocated 口径）

| 阶段 | 静态图预测 | NPU 快照实测 | 相对误差 | 预测峰值位置 | 实测峰值位置 |
|---|---:|---:|---:|---|---|
| 初始化（参数 + 缓冲） | 89.96 MiB | 89.96 MiB | +0.00% | `init_buffer:layer4.2.bn3` | `main:26` |
| Step 1 前向峰值 | 190.40 MiB | 208.69 MiB | -8.76% | `fc` | `functional.py:batch_norm:2822` |
| Step 1 反向峰值 | 252.54 MiB | 257.33 MiB | -1.86% | `bwd:layer3.0.conv2` | `cpp_autograd` |
| Step 1 优化器前基线 | 180.39 MiB | 180.39 MiB | -0.00% | `bwd:drop_leaf_grad` | `end_of_line_13` |
| **全局峰值（Adam 步）** | **449.66 MiB** | **449.66 MiB** | **+0.00%** | `adam._foreach_sqrt:fc.bias` | `adam.py:_multi_tensor_adam:706` |
| Step 1 优化器后清零前 | 359.90 MiB | 359.90 MiB | +0.00% | `adam._multi_tensor_adam_update` | `before_line_15` |
| Step 1 清零后常驻基线 | 269.47 MiB | 269.47 MiB | +0.00% | `end_train_one_step:step1` | `end_of_line_15` |

## 范围与局限说明

1. **预测口径为 `allocated`（逻辑活跃张量占用）**：不含 NPU CachingAllocator 的 `reserved` 池缓存、段碎片及 CANN 上下文底座。
2. **前向差额来源（`-18.29 MiB`）**：实测快照显示 `torch_npu` 在 `batch_norm` 和 `_max_pool2d` 内部会通过框架分配器短暂申请/释放一块 `16,777,728 B`（`16.00 MiB`）的 CANN 算子临时工作区，纯算子输入/输出计算图未把算子内部临时 workspace 计入前向张量列表。
3. **全局峰值吻合关键**：PyTorch 2.x 默认 `Adam(foreach=True)` 走 `_multi_tensor_adam`，会一次性为所有 161 个参数同时申请 `exp_avg_sq_sqrt` / `denom` 临时列表（`89.75 MiB`），导致真实全局峰值不在前/反向而在优化器步；静态图把它显式建为 `OpNode` 后，峰值位置与大小均准确命中。
