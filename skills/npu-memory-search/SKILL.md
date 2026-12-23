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

- 两个寻优脚本都接受 `--hardware` 或 `--hardware-profile`。有目标环境时，先查 [硬件规则与容量口径](../../docs/显存建模.md#硬件和算子实现)。单卡预算取实际总容量减去已指定的预留与独立通信缓冲，再与用户的逻辑上限取较小值。检查报告 `hardware.budget`。不得将设备总容量、当前空闲显存和训练峰值混用。

- 读取模型结构、卡数和用户提供的训练脚本或配置。模型、任务、训练范围、序列长度、全局批量、精度、优化器保持固定。若用户要求全参训练，不把微调当作候选。
- 只给模型和卡数时，先从现有材料推导缺失信息，在报告里列明假设。全局批量等于每卡微批量 × 数据并行度 × 梯度累积步数。数据并行度等于卡数除以 TP、PP、CP 的乘积，分片组大小和 EP 不重复计入。
- 每卡逻辑预算用 `--capacity-gib`。仅在允许 CPU 卸载时加入 `--allow-offload`，所有进程合计的主机预算用 `--host-capacity-gib`。主机容量未知时注明卸载方案的前提。物理卡容量还需要给分配器、通信库和未建模工作区留出空间。

## 选择入口

同一任务内的相邻配置优先复用 `prepare_prediction_context`。调整局部节点时用 `patch-graph`，变更计划时向 `review-graph` 提供 `--draft-plan`，生成清单时可用 `--reuse-review` 复用依赖未变的判断。检查冲突、未决项和候选覆盖。快速诊断跳过额外试算，只用于初筛。最终推荐方案需按实际图和计划完整复算。

自动图是草稿。Agent 先按[建图复核流程](../npu-memory-modeling/references/source_to_graph_guide.md#agent-review)检查源码，修正缺失算子、张量生命周期和分片布局，再把 `--model-graph reviewed.json --require-graph-review`、同一份 `--plan`、`--facts` 和 `--evidence-root` 交给搜索器。只用自动图试算时，`screening_only=true`，排名仅供初筛，方案导出到 `screening/`。检查各进程的 `source_events` 和 `prediction_pending`。无法核实的关键分支保留风险说明。

训练源码启用词表分块交叉熵时，检查 `loss_mode` 和 `tile_schedule`。显式搜索可用 `{"loss_tile_tokens":["source",0,128,64]}`。`"source"` 只用于搜索，重放时省略该字段，让预测器按目标框架源码推导。0 保留输入图损失，正整数指定每块 token 数。

**通用模型。** 用[预测 Skill](../npu-memory-modeling/SKILL.md)核对模型、训练框架和后端。优先利用已有源码和全局计算图，按[构图指南](../npu-memory-modeling/references/source_to_graph_guide.md)补齐复杂模型。用户无需手工准备各并行拓扑的图。下面用仓库内的 MoE 图演示[通用搜索](./scripts/search_config.py)。

```bash
python skills/npu-memory-search/scripts/search_config.py --model-graph skills/npu-memory-modeling/examples/deepseek_mla_moe_4l_graph.json --cards 4 --global-batch 8 --auto --budget 12 --export-dir outputs/moe-plans --out outputs/moe-search.json
```

- 对 [源码提取流程](../npu-memory-modeling/references/fact_pipeline.md)支持的简单模型，可用 `--model-source model.py --signature signature.json` 替换 `--model-graph`。签名指定 `loss` 为 `square_mean_loss` 或 `cross_entropy`，后者另需 `labels_shape`。改变微批量需要原始图保留符号维度 `B`。
- 有起始方案时传 `--plan plan.json`。没有时从 PyTorch FSDP2、BF16 全量训练、融合 AdamW 开始。两种搜索入口均支持 `--evidence-root DIR --config train.json --trainer train.py --entry FUNCTION`。核对未识别的训练选项。
- 用 `--source` 逐个列出基准框架源码。若已有事实报告，改用 `--facts facts.json`，保留 `--evidence-root`，不要同时传提取参数。用 `--framework-sources` 指定 JSON 文件，例如 `{"mindspeed":{"config":"ms.json","sources":["optimizer.py"]}}`。框架材料路径相对证据根目录。切换框架后核对 `evidence_files` 和 `source_events`。
- 固定条件用 `--training-requirements` 指定 JSON 文件，例如 `{"global_batch":8,"seq_len":2048,"trainable_scope":"full"}`。与 `--capabilities` 的可选值列表分开。检查候选的 `overrides`、`prediction_assumptions` 和 `prediction_pending`。有峰值的候选仍可能存在待确认假设，缺少必要规则的候选单列为 `unresolved`。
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
- FSDPTurbo 用 `fsdpturbo`，固定 Python 包 0.1.0 和源码 v26.2.0 的 `native` 路径。核对 `framework_baselines` 中的提交、二维网格及专家包装模块。开启 EP 后，独立搜索 `expert_fully_shard_parallel_size`，检查计划里的专家 FP32 归约和分片规则。用户指定 `custom` 实现时需另核源码。导出的预测计划不能直接传给 FSDPTurbo 启动训练。
- 框架或算子变化时，复用仍适用的规则，重新生成受影响的图、放置和生命周期。检查 `cp_policy.source`，内置 CP 自动推导支持 `all_gather`。不能把指定的环形交换替换成默认的完整 K/V 聚合。仅在语义等价时考虑融合注意力或分块交叉熵。
- 需要自定义预测时，使用 `mempred.optimize_configurations(fixed, space, predict)`。预测函数每次接收一份候选配置，返回所有进程和事件的最高分配字节数。已知非法候选用 `InvalidConfiguration`，缺少预测规则用 `UnmodeledConfiguration`。暂停、补规则与续搜见[搜索说明](../../docs/显存建模.md#按峰值归因搜索训练配置)。

## 批量复核候选

当普通模块用输入尺寸选择分支或展开分块循环时，优先保留 `--model-source` 和 `--signature`。微批量改变相关尺寸时，预测器重新建图，`history[].graph_rebuilt` 记录是否发生重建。只有旧图或新分支暂时无法解析时，查看 `unresolved`，按原始源码补足输入后重搜。

需要正式推荐时，通用搜索加 `--review-dir outputs/review`。源码和依赖放在 `--evidence-root` 内。已有 `--facts` 时核对它是否完整索引相关源码。下面的文件名代表本次工作负载，`space.json` 可用 `{"micro_batch":[1,2]}`。

```bash
python skills/npu-memory-search/scripts/search_config.py --model-source model.py --signature signature.json --evidence-root . --plan plan.json --space space.json --review-dir outputs/review --out outputs/first.json
python skills/npu-memory-search/scripts/search_config.py --model-source model.py --signature signature.json --evidence-root . --plan plan.json --space space.json --review-dir outputs/review --review-responses answers.json --out outputs/second.json
```

1. 首次调用后看 `outputs/review/work/review.md` 和 `queue.json`。按[批量复核协议](../npu-memory-modeling/references/source_to_graph_guide.md#batch-protocol)查源码，依据 `answers-template.json` 填写 `answers.json`，保留队列摘要。尚无可推荐项且等待复核时退出码为 2。
2. 保持相同输入和复核目录，每次换新报告路径。基础复核后可能出现新的候选问题，按最新队列继续答复。查看 `review_batch.case_status`、`invalid`、`errors`、`blockers`、`skipped`。每次调用重跑搜索，同一批次的复核记录会保留。此模式不使用 `--resume-from`。
3. 不同框架的候选可以在同一批次复核。用 `review_batch.target_baselines` 核对目标版本和策略，查看各任务的 `candidate.json` 和 `candidate_facts.json`。核对 `target_baseline.derived_fields` 中的预设推导项，重点检查 `verification.pending` 和实际配置对预设的改动。`evidence_mode=preset` 表示缺少目标框架源码，交付时保留这项假设。`indexed` 表示已提供目标证据，仍需核实其覆盖范围。
4. 所有相关进程通过后才重新预测并更新排名。需修改基础图或计划时先在预测侧修订，再用新目录重搜。自定义事件程序和外部源码查询沿用独立预测复核。

## 交付与复核

1. 多框架搜索先看 `framework_allocation` 的基础配额和各框架成功试算数。查看 `complete`、`stop_reason`、`remaining`、`rejected`、`unresolved`、`review_required_ids`。未完成时只报告已评估且可排名的方案。若 `best=null`，先查待复核项、预算和拒绝原因，不能直接断定无解。
2. 用 `recommendations` 和 `framework_best_ids` 中的编号查 `solutions` 的字符串键。给出最低峰值、无卸载及均衡方案，注明重合或缺失项。均衡方案按显存约束内的操作次数估计开销，未给约束时上限为最低峰值的 110%。这项指标不能预测吞吐。
3. 报告各框架目标版本、实际策略、分片组、关键参数、最坏进程、触发事件和峰值分项。列出假设和 `unknown_items`。区分模拟方案与可启动配置。
4. 用原始训练输入、相同证据和固定条件恢复[预测上下文](../../docs/显存建模.md#单次预测与搜索共用的接口)，读取 `choice.json`，用 `predict_rank(ctx, choice, rank=best["worst_rank"])` 重放。核对 `resolved_config.json`、峰值和触发事件。只用预设时也可以把已变换的 `graph.json`、`plan.json` 交给预测 Skill，不再传 `--options`。导出计划从 rank 0 开始，其他进程需要更新计划副本中的 `rank` 和 `pp_stage`。峰值一致只验证内部一致性。

单独诊断时可按 `history[id].review_blockers` 逐进程处理。`--export-dir` 下的 `review_required/<id>.json` 只含候选改动。对 `recheck_candidate` 使用 `review-graph --rank N --options review_required/<id>.json`，保留基准计划、全局批量和证据，填写复核表后用 `--decisions` 绑定。下一进程使用上一步输出的完整图，保留已绑定回执。基础图有阻断项时先修正基础图。回执更新后重新搜索，不沿用旧报告续搜。
