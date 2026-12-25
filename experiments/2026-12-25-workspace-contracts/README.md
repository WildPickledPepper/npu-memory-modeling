# A2 离线工作区 v2

在 910B4、CANN 9.2.1、torch_npu 2.10.0.post7、ACLNN、数学模式 0 的目标环境假设下，预测或搜索时显式传入 `--hardware-profile evidence/2026-12-25-workspace-contracts/profile.json`。此步骤不连接设备，没有未命中时的远程查询。无偏置线性层假定连续 ND 操作数、连续输出梯度和先计算权重梯度。输入布局或框架实现不符时须重新核对。

## 结果与边界

在[同一批 170 份图](../../evidence/2026-12-25-workspace-contracts/graphs.csv)上，按来源、操作和阶段逐项对齐到上一版的 1,671,098 次调用。工作量包括 R15 的 144 份图、六卡 15 份和既有搜索 11 份。沿用原实验对旧搜索图 `ctx_v` 的 `reshape` 适配。覆盖次数包括多个训练步、重算和重复层。

| [状态](../../evidence/2026-12-25-workspace-contracts/coverage.csv) | 调用次数 | 含义 |
| --- | ---: | --- |
| exact | 861307 | 匹配了同一描述符的记录，仍依赖目标环境和实际派发一致 |
| empirical | 6593 | 已有经验公式或相邻形状估计 |
| conditional | 313256 | 按参考执行分支复算，实际实现和工作区仍待验证 |
| alias_or_no_allocation | 481248 | 视图或该图没有独立分配事件 |
| explicit_buffers | 8694 | 收发张量由原有通信模型计入 |

上版的 260,012 次未决或部分未决在这些图上已全部进入明确处理路径。新旧版本分类有变化，条件估计数不能直接作为原未决数的替代。修复切片下标覆盖事件起点的错误后，18,735 次切片前向恢复为别名。上述计数不表示真实硬件验证率。其他形状、未识别的用户程序或没有相应分配事件的复合路径仍可返回 `unknown`。

[六卡回归](../../evidence/2026-12-25-workspace-contracts/six.csv)按历史第 3 步各自的 `max_memory_allocated()` 对账。90 个逐卡点的平均绝对百分比误差为 1.3513%，最大 4.5062%。上一版分别为 1.3516% 和 4.5131%。这些历史点没有独立盲测意义。工作区覆盖扩大后，对这批整步峰值的影响很小。

[来源核对](../../evidence/2026-12-25-workspace-contracts/lineage.csv)覆盖 R11–R14 的 439 份旧记录。核对模型源码、模型配置、训练入口摘要、文本形状、基础精度及并行选择，再以当前同源展开图替换旧版聚合图。13 份辅助输入不同，3 份流水调度不同。保留这些差异。按[旧执行计划](../../evidence/2026-12-25-workspace-contracts/archive.csv)比较，406 份复用相同计划，33 份按 22 个不同的图与计划组合复算。使用旧版已解析计划，避免将稀疏配置直接当成完整计划。该过程核对迁移后的工作负载，不证明旧版手写图自身可直接运行，也不继承原审核回执。

## 证据层次

- [已有分配序列](../../evidence/2026-12-25-workspace-contracts/bias.json)可以恢复 30 个带偏置投影的反向工作区。对局部申请、释放序列逐项扫描，计算最大活跃量与最终持有的三个梯度输出之差。检查释放量与工作区请求一一对应。合入后共 1,719 条算子记录和 1,249 条矩阵乘规划记录。
- 在固定的数学模式、转置和物理批次等条件下，每次从规划记录移除一个 token 尺寸。仅允许相邻行数比例不超过 4、左右字节相同且目标行数为 16 的倍数的插值。129 个可插值点全部相符，1,120 个拒绝插值。此为留一检查，不能推断任意尺寸都适用。
- 参考实现的工作区按[分支与局部事件](../../src/mempred/workspace_contracts.py)计算。新图可标注 `rotary_dim`，局部旋转只处理参与的通道，合并时恢复完整头宽度。历史图没有该字段，仍按整头旋转，可能高估临时量。归一化单列平方和均值。广播乘法反向的归约按操作数分别挂接。融合注意力以已采 BNSD 数据按元素规模外推，可变掩码、不同头比例及算法切换没有逐一验证。
- 分组专家使用已采分组调用的临时量作为参考，真实逐专家循环和不均衡分组仍有不确定性。分块损失的矩阵乘按槽位、完整块和尾块分别估计。使用批次为一的 ND 规划记录作代理，无记录时使用已有样本中的分段参考值，未确认 Triton 内部暂存。融合优化器在相应框架中以 PyTorch 融合 AdamW 作为单桶代理。该口径不包含 HCCL 私有显存或分配器碎片。
- [新增探针](sample.py)和[待验证的形状清单](../../evidence/2026-12-25-workspace-contracts/manifest.json)仅供研发。独立容器初始化返回 ACL 507899，未获得可用 NPU，未执行新一轮算子采样。[配置](../../evidence/2026-12-25-workspace-contracts/profile.json)来自此前的独立算子日志和离线模型。没有将本轮探针计划当作实测。

## 复现

在仓库根目录运行。已有的覆盖计数、插值与对账表可直接用 `python -B experiments/2026-12-25-workspace-contracts/check.py evidence/2026-12-25-workspace-contracts` 检查。运行 `python -B -m pytest -q tests/test_workspace_contracts.py` 可在禁止子进程和网络连接的测试中检查 PyTorch、DeepSpeed、MindSpeed、Megatron Core、FSDPTurbo 的联合搜索。该测试使用一个小型归一化图，验证配置传递和离线执行。完整重建需要本地历史输入和 12 月 24 日的独立算子原始日志，选择新的输出目录。

```bash
E=experiments/2026-12-25-workspace-contracts
D=outputs/workspace-v2-check
mkdir "$D"
python -B "$E/recover.py" outputs/ws_variants2.log "$D"
python -B experiments/2026-12-24-offline-operators/replay.py outputs "$D"
python -B "$E/lineage.py" outputs "$D/lineage.csv"
python -B "$E/archive.py" outputs "$D"
python -B "$E/check.py" "$D"
```
