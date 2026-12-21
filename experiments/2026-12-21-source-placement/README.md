# 从框架源码推导包装、分桶和主梯度

本轮使用已经查看过的训练配置和采样数据，检查框架路径和数值回归。所有预测均为每个进程在本地设备上的逻辑分配字节数。实测参考统一取原物理卡、rank 0、第 3 步的 allocated 快照峰值。误差为 `(稳态预测 / 快照峰值 - 1) × 100%`，各组等权。未重新训练，没有把实测量写入框架规则。

## 重点回放

[25 组结果](../../evidence/2026-12-21-source-placement/comparison.csv)使用原训练前材料和已核验摘要的模型图。程序先生成[预测表](../../evidence/2026-12-21-source-placement/predictions.csv)和[摘要](../../evidence/2026-12-21-source-placement/predictions.sha256)，再对账。上轮 7 组 Qwen4 的改动不涉及这 25 组。

| 框架 | 数量 | 上轮平均绝对误差率 | 本轮平均绝对误差率 | 最大绝对误差率 |
| --- | ---: | ---: | ---: | ---: |
| PyTorch 2.10.0 FSDP1 | 8 | 4.79% | 1.56% | 6.79% |
| DeepSpeed 0.20.3 | 6 | 0.12% | 0.04% | 0.14% |
| MindSpeed-LLM 与 Megatron Core 0.12.1 | 11 | 1.74% | 1.74% | 3.72% |

- FSDP1 使用 4 组 910B2 和 4 组 910B4。仅提供原始模型图、训练输入、进程号、设备号和模拟步数。程序根据入口的 `mode`、逐层包装循环、根构造调用、根模块存储释放条件和对齐函数，推导 PyTorch FSDP1 的执行计划。原有自定义调度未用于这 8 组的新预测。8 组都走 `FSDP1Runtime`，7 组误差缩小。对齐计算假设图中的参数顺序与真实注册顺序一致。
- DeepSpeed 使用 910B2。训练器直接构造 `AdamW`，脚本检查源码中的 `foreach=False` 和 `fused=False` 并指定单参数更新。程序按配置和已索引实现识别三个 ZeRO 阶段。1、2 阶段的连续梯度桶在首次梯度就绪后分配，归约结束后释放。第 3 阶段的桶在初始化时分配。这两组 ZeRO-3 没有复用手工填写的常驻桶。仅覆盖单通信精度和普通梯度钩子，按参数组近似就绪时刻，尚未复原全部桶内切片与通信时序。
- MindSpeed 使用 910B2。保留原本地模型图和放置。7 组使用绑定的 `FrameworkSpec` 和两步计划，4 组使用三步计划和 `CoreRuntime`。主梯度精度、分桶依据和优化器转换进入执行规则，11 组稳态峰值保持不变。缺少分桶边界时按专家归属和归约精度汇总，不将其解释为已验证的真实桶布局。
- [步数对照](../../evidence/2026-12-21-source-placement/step-control.csv)用相同的新规则，将 12 组从两步改为三步的配置按旧步数重跑。12 组稳态峰值均逐字节一致。该检查的结论仅适用于这 12 组模拟。

## 仍有偏差的路径

第 36 组误差由 +2.15% 变为 −6.79%。[事后检查](../../evidence/2026-12-21-source-placement/matmul.csv)对第 34、36 组的原始快照校验摘要后，按地址、大小、相邻申请与释放事件及 `matmul_backward` 调用栈核对。两组都出现了 701,171,200 字节的短时分配。第 36 组的申请事件 6903 触发峰值，事件 6904 即释放。第 34 组的同类分配没有触发峰值。两组的输出头反向距离预测峰值分别为 2,359,416,832 和 193,816,960 字节。当前输入不能证明该分配对应的具体后端算法或通用大小公式，预测仍保留未知项。

`nearest_workspace` 只按改变峰值所需的最小额外字节数排序。第 36 组最近的是查询投影，实际触发的则是输出头。复核大张量算子时还要看 `peak_impact` 中其他签名。这里的阈值仅用于确定检查优先级。

## 合并回归

[全量对账](../../evidence/2026-12-21-source-placement/all.csv)逐一检查 25 组重点回放、112 组其他历史图、7 组 Qwen4 近似图的编号、卡数、进程和物理设备。后两部分与上轮的稳态峰值逐字节一致。144 组平均绝对误差率由 1.06% 降至 0.88%，89 组四卡平均为 1.22%。139 组误差不超过 5%，其余为 36、38、53、60、126，最大为第 38 组的 8.84%。95 组使用第 2 步稳态估计，49 组使用第 3 步。历史图和已知样本回归不能验证从任意新源码自动生成完整动态图的精度。

## 复现

在仓库根目录运行，使用新的输出目录，需保留本地训练前材料、R7/R8 封存包、源码清单及上轮对账表。`check_matmul.py` 还需要原始快照及支持 `hashlib.file_digest` 的 Python。

```powershell
python -B experiments/2026-12-21-source-placement/replay.py outputs/p1-source-placement-final
python -B experiments/2026-12-21-source-placement/replay.py outputs/p1-source-placement-final --score
python -B experiments/2026-12-21-source-placement/replay.py outputs/p1-source-placement-final --control
python -B experiments/2026-12-21-source-placement/check_matmul.py outputs/p1-source-placement-final
$other = 1..133 | Where-Object { $_ -notin @(34,36,41,42,43,62,67,89,91,97,98,99,106,108) -and ($_ -lt 54 -or $_ -gt 60) }
python -B experiments/2026-12-21-prediction-consistency/replay.py outputs/placement-112-recheck --ids $other
python -B experiments/2026-12-21-framework-lifecycle/replay.py outputs/placement-qwen4-recheck
python -B experiments/2026-12-21-source-placement/compare_all.py outputs/p1-source-placement-final outputs/placement-112-recheck outputs/placement-qwen4-recheck
python -B -m pytest tests -q
```
