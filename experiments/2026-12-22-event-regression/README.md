# 事件级回归

本次使用 R13 已封存的工作副本做事后诊断。先按训练前输入运行新引擎，全部结束后才打开旧对账表。已知历史问题参与了开发选题，结果不能代表新盲测。未修改旧封存，未向预测器输入快照、峰值或样本修正系数。

## 口径与结果

对照同一训练配置、进程 0、原物理设备、第三步的逻辑分配峰值。144 例均可运行。只汇总原先正式封存的 143 例，保留第 113 例的原诊断身份。7 例从原训练前清单追加同一框架目录中的 NPU 分组矩阵乘法源码并校验摘要，见[逐例结果](../../evidence/2026-12-22-event-regression/comparison.csv)的 `extra_source_sha256`。回放使用未绑定的修订图重新解析源码，未将旧回执当成新复核。

| 指标 | R13 | 事后回放 |
|---|---:|---:|
| 每卡平均绝对百分比误差 | 1.2365% | 0.6929% |
| 每卡平均绝对误差 | 0.1465 GiB | 0.0703 GiB |
| 误差绝对值超过 5% | 8 | 4 |
| 低估例数 | 140 | 129 |

16 例改善，126 例字节数不变，1 例退化。第 58 例在分块损失反向到达峰值，误差从 −0.22% 变为 +4.31%。层外混合模块新增的归一化和门控保存量会跨过损失计算。仍需核实损失分块方向、真实有效 token 和内部张量释放时刻。

## 按事件验收

- 单分片专家组的归约先申请输出，在有梯度除数时产生同精度的临时结果，复制后释放。多分片组走 ReduceScatter。121、122、125、126 的新峰值均落在除法事件，误差绝对值为 0.29%–0.53%。只有同质包装单元才能使用独立组调度，混合组保留警告。
- 134–136、141–143 的已索引源码从配置读取注意力 dropout，原图直接填零没有证据。新复核列为冲突，诊断路径保留训练激活假设。显式配置为零时仍走无 dropout 路径。再次正式封存前须修正原图。
- 归一化、门控和分块递归计算按源码模式、形状和实现选择推导保存量。分组矩阵乘法返回转置视图时，按连续参数布局计入梯度累积复制。60 号从低估 33.42% 降为低估 5.61%，新峰值发生在梯度累积，存储量和算子内部顺序仍有近似。7 例多模态平均绝对百分比误差从 6.58% 降到 2.12%。
- 113 的检查不再把不同父路径下的两个同名叶节点当作同一实例的直接子模块。未按正式预测重新计分。
- 36、38、53 的矩阵乘法反向工作区仍未匹配，回放值不变。预测仍需匹配版本、布局及派发信息。不能用训练分配记录填入算子签名。

## 复现

```powershell
python -B experiments/2026-12-22-event-regression/replay.py outputs/r13 outputs/event-replay-new.csv
python -B -m pytest -q tests
```

`replay.py` 只接受新输出路径。单元测试检查临时量分配和释放、归约分支、重算边界、显式覆盖、工作区与事件归属，独立于本地历史数据。

## 昇腾工作区查询

仅在设备使用获得授权、版本和硬件完全匹配、确认无偏置线性层走先算权重梯度再算输入梯度的 ACLNN 路径时使用。推导依据为 [Ascend op-plugin 的 MatmulBackwardKernelNpuOpApi.cpp](https://github.com/Ascend/op-plugin/blob/7.3.0/op_plugin/ops/opapi/MatmulBackwardKernelNpuOpApi.cpp)。区别于其他返回布局和调用顺序。首个矩阵乘法时输入梯度还未分配，计算同一模拟事件的额外工作区时需扣除该差额，两个顺序工作区取最大重叠量。

在已加载 CANN 开发环境的 Linux 昇腾主机上构建[查询工具](../../src/probes/matmul_workspace.cpp)。按安装版本确认头文件和链接目录。工具使用空操作数申请真实设备内存，只查询规划接口，不执行矩阵乘法。每个查询在独立进程完成。先核实输入和输出梯度连续、权重连续、布局为 ND，以及 `cubeMathType` 与当前运行环境一致。运行诊断得到新签名，旧签名缺少 `input_grad` 字段，需要重新生成。

```bash
c++ -std=c++17 src/probes/matmul_workspace.cpp -I"$ASCEND_HOME_PATH/include" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lopapi -o matmul_workspace
python skills/npu-memory-modeling/scripts/predict_memory.py query-matmul-workspace \
  --summary "$SUMMARY" --node "$LINEAR_NODE" --device "$DEVICE" --math-type "$MATH_TYPE" \
  --query-tool ./matmul_workspace --out workspace.json
```

查询结果作为 `backend.workspaces` 中的一条记录使用。当前 Windows 环境没有可用的 CANN 开发环境和昇腾设备，仅以模拟查询响应验证 Python 的形状、顺序、峰值和释放逻辑，C++ 工具未在真实设备编译或执行。
