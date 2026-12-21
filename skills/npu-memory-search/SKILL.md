---
name: npu-memory-search
description: >-
  给定模型和算力资源，搜索训练显存峰值最低的可行配置。用于根据卡数、单卡容量、全局批量等约束
  选择框架、分片、并行、重计算和卸载方案，或为现有配置寻找更省显存的替代方案。
  Find and compare training configurations under GPU/NPU memory constraints.
---

# 训练配置寻优

根据模型、算力资源和固定训练要求，最小化所有进程、所有模拟事件中的最高逻辑分配量（allocated）。如果用户只想知道给定方案的峰值或峰值来源，使用 `npu-memory-modeling`。

两个 Skill 依赖同一仓库的 `src/mempred`。以下命令从仓库根目录运行。每次选择新的输出路径。寻优只做离线估算，不启动训练。

## 先确定哪些条件不能改

- 读取模型结构、卡数和用户提供的训练脚本或配置。模型、任务、训练范围、序列长度、全局批量、精度、优化器保持固定。若用户要求全参训练，不把微调当作候选。
- 只给模型和卡数时，先从现有材料推导缺失信息，在报告里列明假设。全局批量等于每卡微批量 × 数据并行度 × 梯度累积步数。数据并行度等于卡数除以 TP、PP、CP 的乘积，分片组大小和 EP 不重复计入。
- 每卡逻辑预算用 `--capacity-gib`。仅在允许 CPU 卸载时加入 `--allow-offload`，所有进程合计的主机预算用 `--host-capacity-gib`。主机容量未知时注明卸载方案的前提。物理卡容量还需要给分配器、通信库和未建模工作区留出空间。

## 选择入口

**通用模型。** 用[预测 Skill](../npu-memory-modeling/SKILL.md)核对模型、训练框架和后端。优先利用已有源码和全局计算图，按[构图指南](../npu-memory-modeling/references/source_to_graph_guide.md)补齐复杂模型。用户无需手工准备各并行拓扑的图。下面用仓库内的 MoE 图演示[通用搜索](./scripts/search_config.py)。

```bash
python skills/npu-memory-search/scripts/search_config.py --model-graph skills/npu-memory-modeling/examples/deepseek_mla_moe_4l_graph.json --cards 4 --global-batch 8 --auto --budget 12 --export-dir outputs/moe-plans --out outputs/moe-search.json
```

- 对 [源码提取流程](../npu-memory-modeling/references/fact_pipeline.md)支持的简单模型，可用 `--model-source model.py --signature signature.json` 替换 `--model-graph`。签名指定 `loss` 为 `square_mean_loss` 或 `cross_entropy`，后者另需 `labels_shape`。改变微批量需要原始图保留符号维度 `B`。
- 有起始方案时传 `--plan plan.json`。没有时从 PyTorch FSDP2、BF16 全量训练、融合 AdamW 开始。两种搜索入口均支持 `--evidence-root DIR --config train.json --trainer train.py --entry FUNCTION`。核对未识别的训练选项。
- `--auto` 默认成功试算 32 个候选，另有尝试次数上限。要完整遍历指定的有限空间，用 `--space space.json` 替换 `--auto` 并省略预算。显式空间的卸载选项写入 JSON。示例见[四卡配置](../../configs/search/four-card.json)。

**稠密 Qwen3。** 用户只给 Qwen3-32B 和卡数时，使用[专用入口](./scripts/search_qwen3.py)和[模型尺寸](../npu-memory-modeling/examples/qwen3_32b_config.json)。核对[上游配置](https://huggingface.co/Qwen/Qwen3-32B/blob/main/config.json)与[模型源码](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen3/modeling_qwen3.py)。默认单机、BF16 全量因果语言建模、融合 AdamW，起始为普通注意力，序列长度取 2048 和模型上限的较小值，初始每卡每步一个样本。已知需求时用 `--sequence` 和 `--global-batch` 指定。其他受支持的稠密非共享权重 Qwen3 可给 `--model-config`。

```bash
python skills/npu-memory-search/scripts/search_qwen3.py --cards 8 --auto --budget 32 --out outputs/qwen3-search
```

要给出示例训练器能执行的方案，另选新目录，去掉 `--auto` 单独搜索训练器支持的范围。只有 `launcher_compatible=true` 的推荐方案才导出 `train.json`。用户需要启动命令时，使用[训练脚本](./scripts/train_qwen3.py)、本地 HF 权重、连续小端 int64 词元、学习率、步数和新检查点目录。每个样本需要序列长度加一个词元。可先用普通 Python 和 `--check-only` 检查输入。

## 按框架核对候选

用 `python skills/npu-memory-modeling/scripts/predict_memory.py framework-baselines` 查看框架、版本、策略和来源。默认每个框架固定一个目标版本。两种自动入口都可传 `--capabilities`，例如用包含 `{"framework":["pytorch","deepspeed"]}` 的 JSON 文件限定框架。自定义事件程序保持其既定规则。

- PyTorch 比较 DDP、FSDP1、FSDP2 和 HSDP。FSDP1 的 `reshard_after_forward` 区分 FULL_SHARD 与 SHARD_GRAD_OP。DeepSpeed 比较 ZeRO 1–3，核实分桶时序。
- Megatron Core 与 MindSpeed 比较 DDP、分布式优化器。二者共享部分近似存储规则。核对 `framework_baselines` 中的继承关系、主梯度精度、厂商补丁与桶布局。MindSpeed 的 `use_fused_rmsnorm` 还要核实数值等价性和工作区。
- 框架或算子变化时，复用仍适用的规则，重新生成受影响的图、放置和生命周期。检查 `cp_policy.source`，内置 CP 自动推导支持 `all_gather`。不能把指定的环形交换替换成默认的完整 K/V 聚合。仅在语义等价时考虑融合注意力或分块交叉熵。
- 需要自定义预测时，使用 `mempred.optimize_configurations(fixed, space, predict)`。预测函数每次接收一份候选配置，返回所有进程和事件的最高分配字节数。已知非法候选用 `InvalidConfiguration`，缺少预测规则用 `UnmodeledConfiguration`。暂停、补规则与续搜见[搜索说明](../../docs/显存建模.md#按峰值归因搜索训练配置)。

## 交付与复核

1. 查看 `complete`、`stop_reason`、`remaining`、`rejected`、`unresolved`。未完成时只报告已评估候选中的最佳方案。若 `best=null`，说明当前未找到可行解，检查预算与拒绝原因。
2. 用 `recommendations` 和 `framework_best_ids` 中的编号查 `solutions` 的字符串键。给出最低峰值、无卸载及均衡方案，注明重合或缺失项。均衡方案按显存约束内的操作次数估计开销，未给约束时上限为最低峰值的 110%。这项指标不能预测吞吐。
3. 报告各框架目标版本、实际策略、分片组、关键参数、最坏进程、触发事件和峰值分项。列出假设和 `unknown_items`。区分模拟方案与可启动配置。
4. 需要复核时，把获选的 `graph.json`、`plan.json` 交给预测 Skill。导出计划从 rank 0 开始。复核最坏进程时，在计划副本中设置 `rank=best.worst_rank`，`pp_stage=(rank // (tp_size * cp_size)) % pp_size`，设备编号按实际绑定填写。导出图已应用候选变换，无需再传 `--options`。也可以用原图、原计划、`--global-batch` 与保存了候选 `choice` 的 `--options` 重放。事件峰值一致只验证内部一致性。
