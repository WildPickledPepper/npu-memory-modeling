# NPU / GPU 显存预测与训练配置寻优

这套工具有两个 Agent Skill，共用一个离线显存预测引擎 [`mempred`](src/README.md)。**已有配置，想知道占多少显存，选「显存峰值预测」。已有模型和算力，想知道该怎么配，选「训练配置寻优」。**

| 你的问题 | 选择哪个 Skill | 需要提供 | 得到什么 |
|---|---|---|---|
| 这份配置能放下吗？峰值出现在哪里？ | [显存峰值预测](skills/npu-memory-modeling/SKILL.md) · `npu-memory-modeling` | 模型、完整训练或推理配置，尽量附上源码和环境信息 | 指定进程的静态常驻量、冷启动与稳态峰值、触发事件、存活张量和显存曲线 |
| 有 8 张昇腾卡，训练 Qwen3-32B 怎么配最省显存？ | [训练配置寻优](skills/npu-memory-search/SKILL.md) · `npu-memory-search` | 模型和可用卡数。可补充每卡容量、全局批量、精度等约束 | 已评估方案中最高单卡峰值最低的配置、各框架最佳候选和可复核的预测计划 |

批量预测默认走 `review-batch`。工具负责准备输入、定位证据、复用相同判断、生成待办和封存，Agent 核对实际执行路径，提交判断和局部修订。见[复核协议](skills/npu-memory-modeling/references/source_to_graph_guide.md#batch-protocol)和[批次验证记录](experiments/2026-12-23-review-batch/README.md)。

## 直接对 Agent 说

> 用 `$npu-memory-modeling` 读这份训练脚本、模型源码和配置，预测每张卡的显存峰值，解释峰值时哪些张量还活着。

> 用 `$npu-memory-search` 在 8 张昇腾卡上为 Qwen3-32B 找最省显存的全量训练配置。全局批量固定为 8，禁止 CPU 卸载。其他缺失条件请列出假设。

[Skill 清单](.agents/skills.json)指向整个 [skills/](skills/) 目录。使用时保留仓库中的两个 Skill 和 `src/mempred`。Agent 负责读取模型、训练脚本和框架实现，推导计算图与图外存储规则。用户可以直接提供源码，无需为每种并行配置手写计算图。

## 本地快速上手

使用 **Python 3.11 或更高版本**，从仓库根目录运行。下面的例子使用仓库内的输入，离线试算无需显卡、模型权重或训练环境。每次运行请使用新的输出路径。

**指定目标硬件。** 预测和两个寻优入口都接受 `--hardware A3` 或 `--hardware-profile device.json`。只给卡型时按[硬件知识库](src/mempred/hardware.py)识别架构，不猜测单卡容量。可用下面两条命令分别离线查规则、在昇腾主机上读取单个逻辑设备的型号和总显存。

```bash
python skills/npu-memory-modeling/scripts/predict_memory.py hardware-capabilities --hardware A3
python skills/npu-memory-modeling/scripts/predict_memory.py probe-hardware --device 0 --out device.json
```

参考[硬件配置示例](configs/hardware/ascend-example.json)填写实际 CANN 版本、算子实现、通信缓冲和预留显存。示例数字仅用于演示。搜索按[单卡预算](docs/显存建模.md#硬件和算子实现)过滤候选，预测报告仍区分张量分配峰值和外部开销。

### 1. 预测给定配置的显存峰值

用 [Qwen2.5-0.5B 计算图](skills/npu-memory-modeling/examples/qwen25_0.5b_graph.json)和[四卡 FSDP2 计划](skills/npu-memory-modeling/examples/sample_plan.json)预测 rank 0 的显存。这里固定训练参数，按预设的框架规则试算。

```bash
python skills/npu-memory-modeling/scripts/predict_memory.py predict --model-graph skills/npu-memory-modeling/examples/qwen25_0.5b_graph.json --plan skills/npu-memory-modeling/examples/sample_plan.json --out outputs/peak
```

打开 `outputs/peak/curve_report.html` 查看曲线，在 `prediction_summary.json` 中查看冷启动与稳态峰值、假设和未覆盖项。`event_table.csv` 提供完整事件明细。多卡初查可用 `predict --all-ranks`，保留模型和计划参数，指定新输出目录后查看 `ranks.json`。逐卡诊断不生成正式封存，正式复核按各进程的实际计划分别绑定。见[逐卡布局与负载](docs/显存建模.md#逐卡布局与负载)。

专家并行（EP）大于 1 且未指定路由矩阵时，逐卡诊断默认同时给出均衡预测和 `ep_upper_bound`。后者按各卡独立的最大接收行数复算显存。要让单次预测或搜索直接采用这种负载，在计划中设置 `"ep_routing": "upper_bound"`。详见[专家路由上界](docs/显存建模.md#专家路由上界)。

在匹配的昇腾环境中，可用 `query-matmul-workspace --all-linear` 批量查询无偏置线性层前反向工作区，再用 `--hardware-profile` 离线预测。见[适用条件和验证](experiments/2026-12-24-aclnn-workspace/README.md)。

目标环境为 A2 的 910B4、CANN 9.2.1、torch_npu 2.10.0.post7 时，核实 ACLNN 派发、连续 ND 线性层、数学模式和参考实现后，预测与搜索可使用 `--hardware-profile evidence/2026-12-25-workspace-contracts/profile.json`。本地无需 NPU 或 CANN。`framework_profile.audit.workspace_coverage` 中的 `conditional` 表示依赖实现假设。见[使用范围和复算](experiments/2026-12-25-workspace-contracts/README.md)。

<details>
<summary>有训练脚本和框架源码时，如何核对实际执行路径？</summary>

用 [输入核验流程](skills/npu-memory-modeling/references/fact_pipeline.md)检查模型结构、框架版本、封装代码及实际生效的配置。简单模型支持从源码静态提取计算图，其他模型按[构图指南](skills/npu-memory-modeling/references/source_to_graph_guide.md)处理。自定义框架通过 [FrameworkSpec](skills/npu-memory-modeling/references/framework_program.md) 描述聚合、拷贝、释放和梯度交接。

下面用仓库内的合成训练器演示。查看报告中的 `framework_profile.audit.review_queue`，确认哪些假设可能改变峰值。

```bash
python skills/npu-memory-modeling/scripts/predict_memory.py predict --evidence-root skills/npu-memory-modeling/examples --config demo_train_args.json --source demo_trainer.py --model-graph skills/npu-memory-modeling/examples/qwen25_0.5b_graph.json --plan skills/npu-memory-modeling/examples/demo_plan.json --framework-spec skills/npu-memory-modeling/examples/demo_framework.json --out outputs/demo-prediction
```

</details>

### 2. 根据模型和算力搜索训练配置

**通用入口**支持已有计算图或符合条件的模型源码。下面用四卡 MoE 样例，固定全局批量为 8，最多成功试算 12 个候选。

```bash
python skills/npu-memory-search/scripts/search_config.py --model-graph skills/npu-memory-modeling/examples/deepseek_mla_moe_4l_graph.json --cards 4 --global-batch 8 --auto --budget 12 --export-dir outputs/moe-plans --out outputs/moe-search.json
```

**只有模型名和卡数时**，Agent 先补齐模型结构和训练假设。稠密 Qwen3 已提供[专用入口](skills/npu-memory-search/scripts/search_qwen3.py)。下面用内置的 [Qwen3-32B 配置](skills/npu-memory-modeling/examples/qwen3_32b_config.json)，假设单机、序列长度 2048、全局批量 8、BF16 全量因果语言模型训练、融合 AdamW，默认关闭 CPU 卸载。

```bash
python skills/npu-memory-search/scripts/search_qwen3.py --cards 8 --auto --budget 32 --out outputs/qwen3-search
```

搜索保持模型、任务、训练范围、序列长度、精度、优化器和全局批量不变。候选可以改变框架、分片方式、并行度、微批量、重计算和算子实现。每个候选按配置重新推导受影响的计算图和生命周期，比较**所有进程、所有事件中的最大显存占用**。

| 想控制什么 | 如何设置 |
|---|---|
| 每卡容量、主机内存 | `--capacity-gib` 限制每卡逻辑分配量。允许 CPU 卸载时加 `--allow-offload`，用 `--host-capacity-gib` 限制所有进程的主机预算 |
| 框架或策略 | `--capabilities` 传入 JSON 文件，例如 `{"framework":["pytorch","deepspeed"]}`。PyTorch、DeepSpeed、Megatron Core、MindSpeed Core 和 FSDPTurbo 各固定[一个目标版本](docs/显存建模.md#按峰值归因搜索训练配置) |
| 搜索范围 | `--auto` 默认成功试算 32 次。通用入口可改用 `--space configs/search/four-card.json` 遍历[指定空间](configs/search/four-card.json)，该样例包含 CPU 卸载 |
| 已有训练要求 | `--training-requirements` 指定固定项的 JSON 文件。通用入口可另传 `--plan` 作为起始配置 |
| 训练和框架源码 | 两个寻优脚本都接受 `--evidence-root`、`--config`、`--trainer` 和可重复的 `--source`，也可直接传 `--facts`。用 `--framework-sources` 分别提供目标框架材料 |

单次预测和寻优共用[候选预测接口](docs/显存建模.md#单次预测与搜索共用的接口)。搜索先按候选实际生效的源码和配置计算逐卡常驻下界，保留下来的候选再逐卡模拟。切换框架时，缺少对应源码的分支使用固定版本预设，并在报告中列出待确认项。

同时搜索多个框架时，先轮流试算，再根据各自的峰值和下降空间分配剩余次数。默认 32 次、五个框架时，先争取每个框架成功试算 2 次，再分配其余 22 次。报告中的 `framework_allocation` 列出各框架实际试算次数。

只搜索 FSDPTurbo 时，用 `--capabilities` 指定内容为 `{"framework":["fsdpturbo"]}` 的 JSON 文件。该分支固定为 v26.2.0 的原生 FSDP2 实现，支持全分片和混合分片，MoE 模型还可搜索专家分片数。

### 3. 看懂结果，复核获选方案

通用示例的报告是 `outputs/moe-search.json`，Qwen3 示例的报告是 `outputs/qwen3-search/search.json`。先看 `complete` 和 `stop_reason`。在 `best.worst_rank` 和 `best.trigger` 查看最高峰值所在的进程与事件。`framework_best_ids` 列出各框架的获选编号。

自动搜索会保留训练源码启用的词表分块损失方案。若 `screening_only=true`，排名仅供初筛。任一进程复核受阻的候选都不参与排名。`best` 为空时先查 `review_required_ids`、预算和拒绝原因。搜索未完成时，结论只适用于已试算且能参与排名的候选。

提供普通模块源码和输入签名后，微批量改变分支或分块循环时，预测器会按需重新建图。通用搜索加 `--review-dir outputs/review` 可[批量复核候选](skills/npu-memory-search/SKILL.md#批量复核候选)。Agent 提交源码判断后，搜索器重新预测通过复核的候选并更新排名。

- `minimum` 给出最低峰值方案，`no_offload` 给出禁止卸载时的最低峰值方案。
- `balanced` 在显存约束内按重计算和通信等操作次数选择，吞吐量需实测。三个推荐可以重合。
- `framework_<名称>` 保存对应框架的最佳候选。仅有可行解的目录会生成。

每个方案目录里的 `choice.json` 记录候选改动，`resolved_config.json` 记录生效配置。使用源码证据时，按[复核步骤](skills/npu-memory-search/SKILL.md#交付与复核)用相同预测上下文和候选改动重放，保留源码推导的框架事件。下例直接用已变换的 `graph.json` 和从 rank 0 开始的 `plan.json` 复核上面的预设 MoE 方案，无需再次应用 `--options`。

```bash
python skills/npu-memory-modeling/scripts/predict_memory.py predict --model-graph outputs/moe-plans/minimum/graph.json --plan outputs/moe-plans/minimum/plan.json --out outputs/replay
```

<details>
<summary>哪些方案可以用示例训练器启动？</summary>

通用的 `plan.json` 用于预测。Qwen3 入口仅为标记 `launcher_compatible=true` 的推荐生成 `train.json`。若希望只搜索[示例训练器](skills/npu-memory-search/scripts/train_qwen3.py)可执行的范围，去掉 `--auto`，另选新目录运行。

```bash
python skills/npu-memory-search/scripts/search_qwen3.py --cards 8 --budget 12 --out outputs/qwen3-jobs
```

实际训练需要单机 PyTorch 2.10、配套 torch_npu 和 CANN、Transformers 4.57.1、safetensors、本地权重及连续小端 int64 词元文件。每个样本需要序列长度加一个词元。准备好输入后可以先离线检查。示例训练入口尚未在目标 NPU 上验证。

```bash
python skills/npu-memory-search/scripts/train_qwen3.py --check-only --job outputs/qwen3-jobs/no_offload/train.json --weights ./Qwen3-32B --tokens ./tokens.bin --steps 10 --lr 1e-5 --save outputs/checkpoint-10
```

检查通过后，实际启动时将 `python` 换成 `torchrun --standalone --nproc-per-node=8`，去掉 `--check-only`，使用任务所需的学习率、步数及新检查点路径。搜索不会启动训练。

</details>

## 预测口径与验证

**历史显存预测 Benchmark** 包含 [161 份训练配置](benchmarks/history/inputs.jsonl)和 [494 个逐卡实测峰值](benchmarks/history/peaks.csv)。只把配置交给预测器，预测完成后用 `python benchmarks/score_history.py predictions.csv` 分口径评分。数据范围、提交格式与缺测说明见[基准说明](benchmarks/README.md)。

[Qwen3-32B 八卡上机验证](experiments/2026-12-21-qwen3-search-validation/README.md)已封存 12 组预测，提供分组采样、运行前检查和逐进程对账脚本，尚未上机。

峰值按每张卡同一时刻存活的存储计算，口径为逻辑分配量（`allocated`）。分配器保留量（`reserved`）、进程占用和整卡占用分别统计。即使预测峰值低于卡容量，分配器碎片、通信库和未覆盖的算子工作区仍可能导致显存不足。

[框架规则库](src/mempred/frameworks/baselines.py)可跨模型复用。Megatron Core 和 MindSpeed 共用部分近似存储规则，实际分桶、通信和厂商补丁仍需核实。[独立验证与回放记录](evidence/README.md)说明特定配置的预测表现。搜索结果与单次预测一致只能证明内部一致性，跨框架排序还需在目标环境验证。

## 仓库导航

| 位置 | 内容 |
|---|---|
| [显存建模](docs/显存建模.md) · [前人工作](docs/前人工作.md) | 口径、方法、支持边界与公开研究 |
| [预测引擎](src/README.md) · [搜索算法](src/mempred/optimizer.py) | 共享的计算图、存储事件、峰值计算和候选排序 |
| [配置](configs/README.md) · [模型样例](skills/npu-memory-modeling/examples/) | 可复现的训练计划、模型图和搜索空间 |
| [实验](experiments/README.md) · [证据](evidence/README.md) · [基准](benchmarks/) | 复现步骤、盲测记录和回放结果 |
| [测试](tests/) · [维护约定](AGENTS.md) · [更新记录](CHANGELOG.md) | 安装 pytest 后用 `python -m pytest -q` 运行测试 |

旧版 `predict_memory.py search`、`skills/npu-memory-modeling/scripts/search_qwen3.py` 和 `train_qwen3.py` 命令仍可使用。新工作流从上方两个 Skill 入口开始。
