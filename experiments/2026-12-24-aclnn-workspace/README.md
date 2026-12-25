# ACLNN 线性层工作区验证

2026-12-24，Ascend 910B4、CANN 9.2.1、PyTorch 2.10.0+cpu、torch_npu 2.10.0.post7。独立容器仅映射物理卡 7，逻辑设备 0，单进程。没有运行分布式训练。以下实验按连续 ND、无偏置 BF16、`cubeMathType=0`、先算权重梯度再算输入梯度的路径验证。查询结果不使用训练峰值。

## 查询

用已核实的硬件环境和图重新生成预测摘要。`linear_layout` 只在其他未标注的线性层都符合该布局时填入。目标主机必须匹配，工具不会自动侦测实际派发和版本。运行时会为输入输出申请设备内存，实际算子只在独立验证中执行。

```bash
c++ -std=c++17 src/probes/matmul_workspace.cpp -I"$ASCEND_HOME_PATH/include" \
  -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lopapi -lnnopbase -o matmul_workspace
python skills/npu-memory-modeling/scripts/predict_memory.py query-matmul-workspace \
  --summary "$SUMMARY" --all-linear --device "$DEVICE" --math-type 0 \
  --query-tool ./matmul_workspace --out profile.json
```

本轮从多份诊断图和独立验证形状合并去重，分两次对[查询清单](../../evidence/2026-12-24-aclnn-workspace/profile.json)中的 203 个描述符调用 `aclnnMatmulGetWorkspaceSize`。可用以下命令复查。每行依次是精度、数学模式、转置标记、右矩阵物理形状及左张量物理形状。0 表示不转置，1 转置左矩阵，2 转置右矩阵。每个返回值只适用于相同实现与描述符。

```bash
python -c 'import json; print(*json.load(open("evidence/2026-12-24-aclnn-workspace/profile.json"))["aclnn_matmul"]["queries"], sep="\n")' \
  | ./matmul_workspace "$DEVICE" --batch
python experiments/2026-12-24-aclnn-workspace/validate.py --device "$DEVICE"
```

## 独立算子

[验证脚本](validate.py)使用形状 `[1,M,K]` 的输入及 `[N,K]` 的权重。每组预热一次后，记录前向和反向各自的 `max_memory_allocated()` 相对该阶段起点的增量，同时保留快照中的申请大小，单位 B。六组[实机记录](../../evidence/2026-12-24-aclnn-workspace/isolated.json)的申请顺序及大小均与输出、梯度和非零查询值一致。快照申请量与分配器计数器增量仍有对齐等口径差异，不据此拟合系数。

以 `M=512,K=1024,N=151936` 为例，反向顺序为权重梯度 311164928 B、工作区 467797504 B、输入梯度 1048576 B、工作区 239469056 B。理论反向新增逻辑峰值为 778962432 B，实测计数器增量为 778963456 B。两个工作区不同时持有。第 38 例的设备和 CANN 版本不同，不能移用此处同形状的查询值。

## 历史回归

```bash
python -B experiments/2026-12-24-aclnn-workspace/replay.py outputs/six-skill-r1 outputs/aclnn-replay.csv
```

[复算脚本](replay.py)核验上述独立调用，并使用六卡历史 A/B/C 组 rank 0 的图与计划做两次离线诊断，仅切换查询缓存。历史进程对应物理卡 0，此次没有占用该卡。参考值是第 3 步的 [allocated 计数器](../../evidence/2026-12-24-six-card/review/)。按同一路径假设复算，不继承封存结论，不代表逐节点运行时派发已确认。

[15 例复算](../../evidence/2026-12-24-aclnn-workspace/replay.csv)的平均绝对百分比误差从 6.2551% 降到 5.7064%。A07、A08 的峰值事件转为输出头反向，A07 的误差从 −12.7058% 变为 −4.5131%。其余 13 例全程稳态峰值不变。A01、A09 和 C 组的共享梯度加法仍需独立调查。未验证其他算子、不同版本、非连续输入、不同反向顺序、跨流额外持有或整卡占用。
