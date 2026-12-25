# A2 算子工作区逐项核对

2026-12-24，Ascend 910B4（A2），Toolkit 和 ops 安装清单均为 CANN 9.2.1，PyTorch 2.10.0+cpu、torch_npu 2.10.0.post7，矩阵乘 HF32 关闭。最终独立算子样本使用物理卡 7（容器逻辑设备 1）。通信对照使用物理卡 6、7，分别对应逻辑设备和进程 0、1。未映射物理卡 0、1。

## 覆盖范围

[实机探针](probe.py)对引擎 `emit_forward` 中 71 种图操作逐项构造代表性调用，另测共享梯度加法和 AdamW 单张量、foreach 更新。共 [230 个同步窗口](../../evidence/2026-12-24-a2-operators/survey.csv)，包含 123 个前向、105 个反向和 2 个优化器窗口。纯索引、无梯度输入等没有独立反向。每个窗口使用预先创建的输入及输出梯度，通过设备同步隔开相邻窗口。

- `plans` 是 CANN 日志里的接口和规划字节数。缓存命中时可能没有新的查询日志。
- `requests` 是 PyTorch 适配层日志里的工作区申请字节数。`events` 用局部编号和有符号字节数保存快照的申请及释放请求，不含设备地址或调用栈。
- `reusable` 表示该窗口已导出到[离线配置](../../evidence/2026-12-24-a2-operators/profile.json)。共 24 类操作的 124 条记录，其中 51 条有明确的零查询结果。正数需同时匹配工作区申请和同址等大、紧邻的申请及释放。配置还包括[上一轮独立查询](../2026-12-24-aclnn-workspace/README.md)的 203 个矩阵乘描述符。
- `chunk_delta` 只覆盖分块内部的注意力片段，`chunked_cross_entropy` 采用两块 PyTorch 参考实现，`index_select_tokens`、`ngram_ids`、`bilinear_grid` 等采用代表性组合。`autograd` 和 `custom_op` 分别使用显式平方反向与融合 SwiGLU 示例。这些结果不能代表任意自定义实现。分组矩阵乘使用两组各 16 行的样例，单独执行输入和权重梯度路径。两次工作区不直接相加。
- 通信对照预分配输入输出，先预热，再记录 AllGather、ReduceScatter 和等分 All-to-All。空记录只说明窗口内未观察到额外分配，无法推出 HCCL 内部占用。通信与视图都不填入零工作区规则。

## 复现

仅在确认设备可用且映射正确后运行。原始调试日志留在本地。以下命令在隔离的双卡容器内执行，两个通信进程共用本机地址。记录文件名与[解析脚本](collect.py)中的进程前缀对应。

```bash
set -eu
export ASCEND_GLOBAL_LOG_LEVEL=0 ASCEND_SLOG_PRINT_TO_STDOUT=1
python3 -u probe.py --device 1 > probe.log 2>&1
export HCCL_CONNECT_TIMEOUT=180 HCCL_EXEC_TIMEOUT=60 HCCL_ALGO=level0:ring HCCL_OP_EXPANSION_MODE=HOST
export WORLD_SIZE=2 MASTER_ADDR=127.0.0.1 MASTER_PORT=25413
RANK=0 python3 -u probe.py --device 0 --exchanges > rank0.log 2>&1 &
pid=$!
RANK=1 python3 -u probe.py --device 1 --exchanges > rank1.log 2>&1
wait "$pid"
grep -E '@@WS|workspaceSize_:|Alloc workspace ' rank0.log rank1.log > comm.log
```

在仓库根目录运行以下命令。解析器只面向上述已核实的版本和探针，切换运行环境时须重新验证。复算需要本地历史图和计划。

```bash
python -B experiments/2026-12-24-a2-operators/collect.py probe.log comm.log outputs/a2-check
python -B experiments/2026-12-24-a2-operators/replay.py outputs/six-skill-r1 outputs/a2-replay.csv
```

## 共享梯度与历史复算

在 BF16 非原地 `add` 中，输入均连续时所测 4 种形状的工作区为零。将其中一个操作数改为转置视图，`[151936,1024]` 和 `[248320,2048]` 分别出现 311166976 B 和 1017120768 B。两种输入顺序均核实。此前[独立线性层实测](../../evidence/2026-12-24-aclnn-workspace/isolated.json)显示输出头的权重梯度可以是转置布局。历史复算对命中该反向路径的输出头和普通稠密嵌入采用这一假设，未从历史误差反求字节数。

[复算](replay.py)使用[六卡历史样本](../2026-12-24-six-card/README.md)已有的图和计划，对比仅有矩阵乘记录与加入算子记录两种情况。统计各进程第 3 步逻辑 allocated 预测相对同进程 `max_memory_allocated()` 的误差。[90 个逐卡点](../../evidence/2026-12-24-a2-operators/replay.csv)平均绝对百分比误差从 5.6993% 降到 1.3516%。30 个点改善，60 个不变。最大绝对误差为 A07 进程 0 的 4.5131%。复算是事后诊断，未重新封存，不能验证未知形状或其他版本的泛化精度。
