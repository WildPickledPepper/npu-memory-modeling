# 框架执行规则与通信存储回放

本次使用已看过的历史输入和快照，验证源码规则是否改变正确的存储和事件。属于事后诊断。没有重新训练或将误差写入预测规则。原始结果见[上一轮对账](../../evidence/2026-12-21-prediction-consistency/cases.csv)。

## 输入与控制变量

7 组 Qwen4 MoE 64E 均为四卡 910B2、PyTorch 2.10.0+cpu、torch_npu 2.10.0.post7、CANN 9.2.0，比较 rank 0、物理卡 4、第 3 步的逻辑 allocated 峰值。使用原始训练前材料和[早期图的近似扩展](../2026-12-21-prediction-consistency/qwen4.py)。按模型源码手动拆开词嵌入、视觉计算和合并操作，普通损失在输出头外部执行，分块损失保留在头内。脚本检查对应源码及文件摘要。这一步只修改本次实验图，未实现任意模型的自动重排。视觉、层内激活、专家路由与分块内核仍有近似。

[逐例结果](../../evidence/2026-12-21-framework-lifecycle/comparison.csv)包含三列预测。`previous_B` 为历史图及当时规则。`control_B` 使用修正后的同一张图和相同训练计划，关闭新增的生命周期覆盖。`steady_B` 使用新图和源码推导规则。后两列用于分离执行规则本身的影响。`snapshot_B` 是原始快照参考值，`error_pct` 按 `(steady_B / snapshot_B - 1) × 100%` 计算。各组等权。

框架入口调用 `ParallelApplier`，本地包初始化选择补丁，配置未提供 `MM_FSDP_BACKEND`，按源码默认 `training` 处理。当前版本选择 `param_group_post_backward_pt29`。复核时需检查实际环境、是否有模型自定义预取覆盖，以及独立通信上下文之间的等待顺序。

## 结果

7 组平均绝对百分比误差分别为历史结果 3.43%、同图关闭新规则 7.83%、同图启用新规则 1.90%。第 56、59、60 组的控制列与新规则峰值相同。第 56 组相对历史误差从 3.15% 增至 3.54%，第 60 组从 3.21% 增至 5.58%。第 59、60 组预测触发点仍为层内聚合反向事件，快照为梯度累加，需展开层内存储后再核对。

| 编号 | 历史误差 | 新误差 | 本次核对 |
| --- | ---: | ---: | --- |
| 55 | −8.91% | +0.47% | 视觉模块前向发起的预取在损失反向峰值时仍持有 1,017,118,720 字节。改回顺序预取后，整步峰值减少同样的字节数。 |
| 58 | −6.56% | +1.88% | 4 个微批次之间出现 3 次持有。在第 2 个微批次的分块损失反向峰值上，前一轮归约输入仍持有 2,034,237,440 字节。改为每轮清理后，整步峰值减少 751,285,508 字节。 |

`forward_prefetch_B` 与 `cross_microbatch_B` 按模拟峰值事件的存活存储分别统计。备选策略的差值由完整事件回放得到，不把存储大小直接当成峰值收益。以上两例还使用 `predict_rank` 的 `release_impact` 复核。不同备选策略的收益不能相加。

其余 137 组按上一轮流程重新运行，逐字段比较未发现变化。合并[144 组结果](../../evidence/2026-12-21-framework-lifecycle/all.csv)，平均绝对百分比误差为 1.06%，136 组绝对误差率不超过 5%。其中 89 组四卡平均为 1.52%。仍有 107 组使用第 2 步预测对照第 3 步快照。该汇总不代表独立盲测、逐卡实测或从零自动建图的准确率。

## 复现

在仓库根目录执行，保留上轮训练前资料、清单、封存包和对账结果，使用全新的输出目录。`--score` 在比对[预测表](../../evidence/2026-12-21-framework-lifecycle/predictions.csv)及其[摘要](../../evidence/2026-12-21-framework-lifecycle/predictions.sha256)后读取快照汇总。

```powershell
python -B experiments/2026-12-21-framework-lifecycle/replay.py outputs/framework-lifecycle-final
python -B experiments/2026-12-21-framework-lifecycle/replay.py outputs/framework-lifecycle-final --score
python -B experiments/2026-12-21-prediction-consistency/replay.py outputs/lifecycle-137-regression --ids (1..53 + 61..144)
python -B experiments/2026-12-21-framework-lifecycle/compare_all.py outputs/lifecycle-137-regression outputs/framework-lifecycle-final
python -B -m pytest tests -q
```
