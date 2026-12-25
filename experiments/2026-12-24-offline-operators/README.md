# A2 跨模型离线工作区

2026-12-24。开发采样只用物理卡 7，容器内逻辑设备 0。Ascend 910B4，CANN 9.2.1，PyTorch 2.10.0+cpu，torch_npu 2.10.0.post7，BF16 主路径，矩阵乘 HF32 关闭。预测与搜索只读取[离线配置](../../evidence/2026-12-24-offline-operators/profile.json)，不导入设备运行时或执行探针。显式启用该配置意味着调用者已确认设备、派发、数学模式、线性层 ND 布局、反向顺序和非原地共享梯度合并。

## 范围

[盘点程序](inventory.py)读取 609 份图，包含 R11 的 7 份、R12 至 R15 各 144 份、六卡 15 份和历史搜索 11 份。不同轮次有重复工作负载。见[操作与框架清单](../../evidence/2026-12-24-offline-operators/inventory.json)。旧计划缺少的配置字段按 `TrainingPlan` 默认值登记。引擎 71 类图操作都登记了执行类别，别名、收发缓冲、分块循环和用户程序分别处理。登记类别不能证明每个底层分支的工作区都已量化。

对 R15、六卡、搜索共 170 份图按绑定进程提取物理形状。11 份旧搜索图在转置后直接 `view`，仅在内存副本将 `ctx_v` 改为 `reshape` 允许复制。未改原始图和回执。无偏置线性层提取 [1,246 个描述符](../../evidence/2026-12-24-offline-operators/linear.txt)，与[规划字节数](../../evidence/2026-12-24-offline-operators/linear_bytes.txt)逐行配对，合并上一轮共 1,249 条。去重只为规划，回填还须实际布局、梯度需求和路径相符。

[注意力独立测试](attention.py)对 [112 组双输入描述符](../../evidence/2026-12-24-offline-operators/products-input.json)保留形状和步长。每组前反向各一次。按分配器申请和请求释放顺序回放，取局部最高存活量减去该调用结束时保留的输出，作为引擎聚合事件的额外空间。见[申请序列](../../evidence/2026-12-24-offline-operators/products.json)。两笔顺序申请不会直接相加。相同模型名或相同元素总数不保证可复用。

另由[局部形状提取](sites.py)收集 993 组[匿名操作数描述](../../evidence/2026-12-24-offline-operators/sites.json)。[独立执行](variants.py)保留操作数步长，采用连续输出梯度。每个操作数的逻辑元素数最多为 2 的 27 次方。未标明用途的 `scalar_pointwise` 不推断为缩放。1,986 个窗口中有 1,369 个通过[导出检查](../../evidence/2026-12-24-offline-operators/variant-bytes.json)，其余保留 `null`。同一签名去重后离线配置共有 1,689 条算子记录和 1,249 条矩阵乘规划记录。命中记录还须满足图中的实际分配时序。独立算子的实际输出梯度若与探针布局不同，需重新核对。

## 公式与独立验证

[170 份图的兼容性复算](../../evidence/2026-12-24-offline-operators/graphs.csv)和[调用状态](../../evidence/2026-12-24-offline-operators/coverage.csv)覆盖 R15、六卡和搜索图。共 1,671,098 次登记，其中 823,668 次精确命中、116,211 次采用经验规则、462,513 次为别名或没有单独分配事件、8,694 次使用显式通信缓冲。另有 259,994 次未决和 18 次已计算分块缓冲但内核暂存未知。扣除别名及显式通信后，有数值的比例为 78.33%。这些计数包含重算和多步重复，不代表独立形状覆盖率、字节覆盖率或预测准确率。

未知项集中在未区分旋转位置编码和缩放的聚合节点、多步骤 SiLU 与乘法、RMSNorm、切片和非连续布局。融合注意力掩码、分组专家、Triton 分块损失、用户自定义操作和厂商融合优化器仍缺部分真实分支证据。对未决路径保留原有图内分配，不把未知内核暂存当作已证实的零。

[采样脚本](sample.py)和[验证程序](validate.py)在独立张量上运行。只用 `Alloc workspace` 与快照同址等大申请和请求释放配对的工作区。比较目标是每个同步窗口内最大单笔工作区申请。该口径不包含输出张量，也不等于多个同时存活工作区之和。`zero_query` 表示窗口有查询且未观察到申请，`no_request` 表示无查询记录也没有看到工作区申请。

开发集 1,346 个窗口。首轮留出 413 个窗口在检查后用于修改适用范围和公式，改标 `review`。冻结公式后另采 `holdout` 的 413 个窗口。主尺寸为 `(160,640)`、`(896,1792)`、`(1792,3584)`，补充尺寸为 `(320,640)`、`(576,1792)`，嵌入另选三组词表和宽度。部分测试只改变批量或空间尺寸，同一底层调用可能重复。见[完整记录](../../evidence/2026-12-24-offline-operators/operators.csv)。

最终 413 个参考窗口中 375 个估计值与观测相同。251 个有正数申请，其中 213 个完全吻合。其余 162 个没有观察到工作区申请，其中 44 个没有查询记录。最大绝对偏差为三维卷积反向的 4,431,872 B，融合注意力反向有一次低估 4,277,248 B。参考公式的适用范围大于自动接入范围。自动接入还要核对实际派发、输入步长和分配事件，不能把单个参考程序的结果当作全部实现的验证。

主要适用限制如下。

- 线性层按物理描述符查询。带偏置、非连续、其他反向顺序或未见尺寸可能未命中。对齐词表的嵌入、梯度相加、归约、Top-K 等另有经验公式。Top-K 只覆盖部分 K 值及最后一维选择。
- FlashAttention 插值只用于已匹配的四头 BNSD、头宽 64、无掩码和无丢弃的样例范围。卷积插值限制输入通道、卷积核和几何条件。不跨分支宣称上界。
- 分组专家实测固定组数与输出宽度。路由偏斜、跨专家排列、动态拆分、实际融合调度仍可能改变临时量。`chunk_delta` 测试的是分块内片段，分块交叉熵使用两块参考实现，`custom_op` 以融合 SwiGLU 为例。不会把它们直接套给任意用户程序、Triton、MindSpeed 或其他补丁。
- 优化器探针覆盖 AdamW 单张量、foreach、fused，小批量参数组。保留引擎已有的分片和临时张量规则，未知厂商融合实现单列。图外通信按显式打包、收发、归约、等待及持有关系计费，不估 HCCL 内部占用或 reserved 碎片。

## 复算

在仓库根目录执行 `inventory.py` 和 `sites.py` 时需要本地历史输入。设备侧脚本需设置 `PYTHONPATH` 包含上一轮 `probe.py` 所在目录。开发阶段用 `ASCEND_GLOBAL_LOG_LEVEL=0 ASCEND_SLOG_PRINT_TO_STDOUT=1`，逐个调用 `sample.py --device "$DEVICE"`，分别不带额外参数、带 `--extra`、`--holdout` 和 `--final`，并将标准输出和错误合并记录。`attention.py --device "$DEVICE" products-input.json` 和 `variants.py --device "$DEVICE" sites.json` 同理。`matmul_workspace "$DEVICE" --batch < linear.txt` 的输出写入 `linear_bytes.txt`。构建方法见[线性层实验](../2026-12-24-aclnn-workspace/README.md)。只将形状描述符传给探针。

```bash
E=experiments/2026-12-24-offline-operators
D=evidence/2026-12-24-offline-operators
python -B "$E/validate.py" "$D" grid.log extra.log review.log products.log final.log variants.log
python -B "$E/replay.py" outputs "$D"
```

复算使用新的输出目录或空的结果文件位置。`replay.py` 使用本地计划和图直接跑事件模拟，不复用已封存审查，也不改写历史预测。[六卡复算](../../evidence/2026-12-24-offline-operators/six.csv)逐卡对照原始第 3 步 `max_memory_allocated()`，90 点平均绝对百分比误差 1.3516%，最大 4.5131%。整步峰值与上一轮 90 点完全相同。其他图以目标环境做兼容性检查，不与不同版本的实测对账。
