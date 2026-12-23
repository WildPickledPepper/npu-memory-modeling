# 源码展开与存储语义回归

## 范围

本轮对普通模块入口、基础张量布局和分块损失做增量改动。保留解码器建图入口、框架事件、静态账本及硬件工作区逻辑。整个回放使用训练前源码和配置，不读取实测数据来决定分块宽度、缓冲数量或工作区大小。

[节点盘点](../../evidence/2026-12-22-storage-lowering/inventory.csv)按原始草稿和 R13 修订图分别统计显式节点。144 例中有 43 例出现 `custom_op`。草稿中 88,617 个节点含 2,425 个聚合节点，修订图中 93,423 个节点含 2,596 个。草稿中路由和加权合并各 389 个，门控线性注意力 343 个，超连接混合和注入四类各 282 个。该统计按名称末段分组，不证明每个节点的内部存储完整。新增图节点可能来自补回原先漏掉的分支。

## 实现和限制

- 普通模块通过静态语法树展开同文件函数、方法、静态分支、有限循环和已知输入的分块拼接。不得运行目标源码。递归调用环、动态控制流、分块范围变化等需复核。显式展开的循环迭代预算为 4,096。分块宽度和维度必须能静态求值。
- [布局运算](../../src/mempred/tensor_layout.py)按元素步长和偏移判断别名、复制和形状兼容性，假定图输入为稠密连续布局。对原地加法检查重叠展开和当前保存的反向数据。没有完整模拟任意原地操作、Python 对象引用或自定义自动求导。
- [分块识别](../../src/mempred/tiled.py)核对启用条件、词表循环范围、前反向预分配、取模写入、等待、尾块和保存项。仅在证据匹配时应用当前支持的 CCE 调度。按槽位和尾块建事件，不逐轮复制同一组内存。模型使用逻辑存储重叠关系，未模拟每条流的设备时间。尚不支持嵌套 token 与词表分块、任意动态调度或组合词表并行。实际有效标签数未知时按全部 token 估算。使用 YAML 的训练入口需安装 `trainer-yaml` 可选依赖。
- [样例图](../../skills/npu-memory-modeling/examples/qwen25_0.5b_graph.json)和基准构图器将跨步长合并多头的操作改为 `reshape`，避免把需要物化的转置结果声明成零复制 `view`。

## 验证

1. [PyTorch 对照](check_torch.py)在本地 PyTorch 2.10.0+cpu 上分别用 CPU、Meta、FakeTensor 核对同一套 180 个布局组合，并检查三种乘法梯度需求下保存的输入。全部通过。
2. [合成网络](check_modules.py)先将 12 个静态预测写入[预测文件](../../evidence/2026-12-22-storage-lowering/module-predictions.json)，再用独立 PyTorch 表达式执行 CPU 前反向。输出形状、反向保存的去重底层存储数量和字节数全部一致。见[逐项记录](../../evidence/2026-12-22-storage-lowering/module-checks.csv)。只验证这些小网络中的操作，未测整卡显存。
3. [历史回放](evaluate.py)读取 144 例修订图及计划。沿用上轮分组矩阵乘法索引，追加训练前清单中同一框架目录下的分块内核。对明确启用分块的 58–60 号，删除实验脚本原先代填的 `loss_tile_tokens=128`，让训练配置和内核决定执行路径。显式指定该选项仍表示模拟 token 分块。每例使用进程 0、原物理设备、第三步逻辑分配峰值。全部模拟完成后才加入同口径参考值。见[逐例对账](../../evidence/2026-12-22-storage-lowering/comparison.csv)。

第 58 例使用 3 个轮转槽位，词表块宽 4,096。峰值在权重梯度缩放，预测 8,896,055,184 B，快照 8,899,741,344 B，偏差从 +4.306% 降至 −0.041%。另 143 例主峰值字节数不变。按原先正式封存的 143 例计算平均绝对百分比误差为 0.663%，每卡平均绝对误差为 0.068 GiB。113 号沿用原诊断身份。没有重新进行全量 Agent 独立盲测。

```powershell
python -B experiments/2026-12-22-storage-lowering/evaluate.py outputs/r13 outputs/layout-replay-new
outputs/meta-check-env/Scripts/python.exe -B experiments/2026-12-22-storage-lowering/check_torch.py
outputs/meta-check-env/Scripts/python.exe -B experiments/2026-12-22-storage-lowering/check_modules.py outputs/module-checks-new
python -B -m pytest -q tests
```

输出文件须使用未占用的路径。PyTorch 对照可用其他已安装匹配版本的 CPU 环境执行。
