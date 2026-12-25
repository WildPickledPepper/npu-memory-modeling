# 历史显存预测 Benchmark

给定一份训练配置，预测第 3 个训练步中每个指定进程的已分配显存峰值，单位为字节。数据目录只含两份文件。

- [inputs.jsonl](history/inputs.jsonl) 每行一份配置，含模型、框架、运行环境、训练参数和待预测的进程与设备。`targets` 指定统计窗口和口径，不含峰值。
- [peaks.csv](history/peaks.csv) 每行一个目标的实测峰值。只在预测结果保存后用于评分。

| 配置编号 | 配置数 | 逐卡记录 | 评分口径 |
| --- | ---: | ---: | --- |
| R15-001 至 R15-144 | 144 | 392 | `snapshot_allocated`，按分配器快照回放第 3 步的峰值 |
| SIX-A01 至 A09、B01 至 B03、C01 至 C03、D01 至 D02 | 17 | 102 | `max_memory_allocated`，训练计数器记录的第 3 步峰值 |

## 使用方法

1. 只把 `inputs.jsonl` 交给待测系统。由它自行准备源码、推导计算图和框架行为。如果依赖额外资料，记录使用的版本与假设。数据中没有预建计算图、复核答案或预测结果。
2. 对每个 `targets` 条目输出一行 CSV。保留原始键，将预测的正整数字节数填写到 `peak_bytes`。先封存预测文件，再运行评分。下面仅示范格式，数值为占位示例。

```csv
case_id,rank,physical_device,step,metric,peak_bytes
R15-001,0,4,3,snapshot_allocated,5000000000
SIX-A01,0,0,3,max_memory_allocated,2400000000
```

```bash
python benchmarks/score_history.py predictions.csv
python benchmarks/score_history.py predictions.csv --allow-partial
```

评分只需 Python 3.11 及标准库。默认要求覆盖全部目标。子集使用 `--allow-partial`，报告同时列出缺失项和各口径的覆盖数。重复键、错误卡号、窗口或口径不符都会报错。每个逐卡点等权，分别报告平均、最大和中位绝对误差（MiB）、平均和最大绝对百分比误差、低估次数。百分比以对应实测峰值为分母。

## 来源和限制

- [R15](../experiments/2026-12-23-review-batch/README.md) 沿用 144 份训练前配置。对照[采样记录](../evidence/2026-12-16-sampling/captures.csv)按进程及物理卡核验快照。383 份单步记录直接回放，另 9 份多步记录按训练步边界取第 3 步。144 个 rank 0 与[原对账表](../evidence/2026-12-23-review-batch/comparison.csv)一致。R15-054 至 R15-060 仅提供已采样进程，不可据此断言整组最坏峰值。原实验的预测复核状态不影响实测标签。
- [六卡采样](../experiments/2026-12-24-six-card/README.md) 包含 Qwen3-0.6B、Qwen3-8B、Qwen3.5-2B 文本模型及 DeepSeek-V2-Lite。逐卡读取[第一批](../evidence/2026-12-24-six-card/steps.csv)、[扩展批](../evidence/2026-12-24-six-card/extended/steps.csv)及 [DeepSeek](../evidence/2026-12-24-six-card/deepseek/steps.csv)的 `peak_B`。rank 0 至 5 对应物理卡 0、1、2、3、6、7。D01、D02 缺少与实测摘要匹配的完整模型配置，`model.config` 留空，保留型号、层数、参数量和配置摘要。
- `model.config` 是模型结构配置，运行设置以训练参数为准。MindSpeed 样例保留原启动参数和全局批量，按实际并行度推导梯度累积。R15 的注意力和损失类型来自训练前输入签名。未记录的环境字段保持未知。模型权重、源码目录、原始快照和私有部署信息均未打包。
- 这些样例已用于开发，适合回归测试。实测口径不含 `reserved` 或整卡占用。数据没有全局最优配置真值，不能用于计算寻优命中率。
