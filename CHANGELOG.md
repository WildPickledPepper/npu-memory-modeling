# 更新记录

## 2026-12-17（源码查找与报告口径）

- 兼容性变更：`predict` 与 `run_prediction` 不再接受仅图和预设的峰值预测。默认要求训练事实与复核过的框架程序；估算需要逐侧检索记录。新增独立 `fetch-source`，封存区分严格预测、估算和基准诊断。
- Skill 区分离线计算与公开源码检索，要求分别核对训练、模型、框架和后端材料，记录检索状态后再考虑估算。批量任务按输入清单核对覆盖，不能只扫描顶层配置文件。

## 2026-12-16（源码事实优先）

- 新增 `extract-facts`、`extract-graph`、`bind-review`、`sensitivity` 和 `predict --require-evidence`。修正将缺省 `zero_grad()` 参数误记为 `False` 的行为。
- 既有框架程序中标为已核验的条目必须重新复核并绑定，改动事件顺序、说明或源码后旧绑定失效。旧预设仍可用作基线。
- [Skill 指南](skills/npu-memory-modeling/references/fact_pipeline.md)说明支持的语法范围、待查项、声明式场景与严格预测的区别。

## 2026-12-16（补测整步峰值）

- 使用六份原始封存预测，扩展双进程 CPU 实验，分别核对整步逻辑存储峰值及梯度后处理增量。[实验记录](experiments/2026-12-16-framework-blind/README.md)列出输入和标量的生命周期差异。

## 2026-12-16（Agent 自主声明框架生命周期）

- 新增 `inspect-framework`、`check-framework` 和 `predict --framework-spec`。自定义执行器按声明处理存储和依赖，不执行目标源码。示例和核验步骤见 [Skill](skills/npu-memory-modeling/references/framework_program.md)。
- 兼容性变更：`TrainingPlan.framework_profile` 默认改为 `custom`。原有预设需显式指定；旧自定义 `RuntimeSpec` 无事件程序时只能显式按假设运行。
- 增加同图不同释放顺序、别名共用、证据失效、缺失规则和泄漏测试。合成测试不等同于未见框架上的独立实测。
- 完成[独立组件盲测](experiments/2026-12-16-framework-blind/README.md)：Horovod、MMCV、FairScale 六种配置，双进程 CPU 梯度后处理增量峰值均吻合。

## 2026-12-16（PyTorch 2.10 FSDP2 反向与 CPU 卸载）

- 分开反向预取、拷出、释放通信结果和权重重新分片。`bwd_prefetch` 未指定时，多分片 FSDP2 默认逆序预取一组，显式 `0` 仍禁用。
- 修正前一组归约输入的释放、最后一份完整梯度的引用，以及权重传入后和梯度回传前的设备精度转换。主机存储不计入每卡 `allocated`。
- 触发栈核对区分 `foreach_reduce` 内的精度转换和归约缓冲分配。原样本复跑及未对齐阶段见[验证记录](skills/npu-memory-modeling/references/validation_matrix.md)。

## 2026-12-16（多步预取与归约分片生命周期）

- 前、反向按不同包装单元分别预取，支持深度大于 1；单副本可显式保留归约分片至反向结束，不产生跨副本 AllReduce。
- 修正流水线先填充后排空（`fill_drain`）倒序反向时的末次回调，以及原地清零时静态梯度账本与动态存储不一致的问题。
- 计算图新增 `repeat` + `blocks` 交错展开；`static --compact` 同时省略 `entries` 和 `group_bytes`。
- [验证记录](skills/npu-memory-modeling/references/validation_matrix.md) 分列原始盲测和事后复跑，未将缺少源码验证的框架假设设为默认值。

## 2026-12-16 (v2.5 可组合 RuntimeSpec 与多框架/多并行修复)

- **新增声明式框架原语 `RuntimeSpec` 与可扩展 CLI/AST 流水线**：
  - 新增 `src/mempred/runtime_spec.py`（`ShardingRule`、`ResidentBufferSpec`、`CustomRuntimeHook`、`RuntimeSpec`），支持通过 `--runtime-spec <json>` 或 `"custom:<name>"` 组合未见训练框架、部分分片（如 FFN-Only TP）、常驻桶缓冲（`Y6`）与 AST 符号钩子；
  - 升级 `frameworks/registry.py`、`config.py`、`static_model.py`、`source_inspect.py` 与 [SKILL.md](skills/npu-memory-modeling/SKILL.md)、[framework_profiles.md](skills/npu-memory-modeling/references/framework_profiles.md)、[schema_and_fields.md](skills/npu-memory-modeling/references/schema_and_fields.md) 及示例 [custom_runtime_spec_example.json](skills/npu-memory-modeling/examples/custom_runtime_spec_example.json)。
- **依据源码生命周期修复核心运行时与算子缺陷**：
  - **HSDP / `noreshard`**：纯 NPU HSDP（`dp_replicas > 1`）正确推迟到 `_root_post_backward_final_callback` 才释放 FP32 `reduce_scatter` 分片与 BF16 `.grad`；`reshard_after_forward=False` 在 copy-out 后释放临时 `AllGather` 通信缓冲；
  - **DDP / Accelerate / `zero_grad(set_to_none=False)`**：区分 `persistent_grad_buffer`（`Y4` 桶）与 `separate_param_grad_copy`（Accelerate `gradient_as_bucket_view=False`），并在 `zero_grad_set_to_none=False` 时保持 `AccumulateGrad` 只在首次步保留而不跨步泄露；
  - **DeepSpeed ZeRO-1/2/3**：修正 `pytorch_optimizer.py` 的 `flat_single_2x_plus_fp32_grad`，严格从分片优化器元素数（由 `y3_optimizer` 反推 `opt_sharded_elems`）计算 `_prepare_fp32_grad_for_sub_group` 与 `_single_tensor_adam_flat` 临时区；
  - **多阶段流水线并行 (`fill_drain`) & 梯度累积生命周期**：`engine.py` 新增基于上下游依赖与 `pp_stage_groups` 自动推断跨 stage P2P 激活/梯度收发；新增 `TrainingPlan.grad_sync_mode`（默认 `"every_microbatch"`），在每个微批次反向末尾正确执行 `_root_post_backward_final_callback` 排空 `pending_rs`，避免 `fsdp.foreach_reduce` 通信缓冲跨微批次泄漏；
  - **MoE 算子健壮性与 Skill CLI/文档可用性**：`benchmarks/model_recipes.py` 增加 `tp_attn_div` 并为 Mixtral/MiniMax 补齐 `moe_intermediate_size -> intermediate_size` 回退；`ops.py` 过滤零字节张量防止 `emitted` 越界，并为 `embedding` 新增可选内核属性 `backward_accum_dtype`；`cli.py static` 置顶 `summary` 并新增 `--compact`；[schema_and_fields.md](skills/npu-memory-modeling/references/schema_and_fields.md) 与 [source_to_graph_guide.md](skills/npu-memory-modeling/references/source_to_graph_guide.md) 补全 `TrainingPlan` 全字段默认值、图/计划职责边界、untied `lm_head`、RoPE `inv_freq` 与早释字段说明。
- **全量验证结果（零标定、零崩溃）**：
  - `pytest -v tests`：**28 passed**；
  - 12 组开源稠密 Held-Out：**6/6** 参数一致、总体 `PeakMAPE = 1.01%`；Ascend ResNet50：**89.96 MiB init / 449.66 MiB peak（0.00%）**；
  - 端到端盲测 `ga1/2/4/8`（16 ranks）：静态底座 `-0.03%`，修复微批次回调后默认配置 `ga2/4/8` `step2:forward` 为 `7.2488 GiB`（`-0.03%`），显式声明内核 workspace 与单缓冲后 `ga1/2/4/8` 全局峰值误差全部为 **`-0.21%`** 且 **`4/4` 命中 `embedding_dense_backward`**；
  - 121 组核心本地采样 / 319 rank-runs（`heldout`、`extended/*`、`parallel/*`、`mindspeed/*`）：**0 崩溃**，Non-Offload `BaseMAPE = 2.41%`、总体 `PeakMAPE = 5.21%`（其中 `zero2 0.03%`、`zero3 0.04%`、`zero1 0.87%`、`ddp 0.81%`、`accelerate 0.85%`、`tp4 1.31%`、`pp4 1.88%`、`mindspeed dp4 1.82%` / `moe_ep1 1.45%`）。

## 2026-12-16 (v2 模型无关架构重构)

- **彻底移除经验常数、实测残余与硬编码模型模板**：
  - 删除 `src/mempred/` 内所有模型家族分支（`model_parser.py`、`in_graph.py`、`off_graph.py`）与默认形状猜测；
  - 删除 `reserved` 经验倍率 `[1.15, 1.45]`（改为仅输出物理下界 `reserved_lower_bound` 并在 `unknown_items` 明示碎片未建模）；
  - 清零 `configs/plans/qwen4_*.json` 中 `base_runtime_bytes` 实测残余值，移除 `keep_last_comm`、提前释放 `lm_head`/`embedding` 通信缓冲等个案特判与 `4 * hidden_size` 启发式阈值。
- **建立模型无关 IR + PyTorch ATen 原语库 + 版本化框架运行时**：
  - 新增 `ModelManifest`、`ir.py`（`ModelGraphSpec` + `repeat`/`first_replace`/符号 `dims` + `ModelGraphBuilder`）与 `ops.py`（25 种 PyTorch ATen 前反向原语 + `custom_op`）；
  - 新增 `src/mempred/frameworks/`（`pytorch_2.10_fsdp2`、`pytorch_2.x_single`、`pytorch_2.x_ddp`、`deepspeed_zero1/2/3`），并在 `seal.json` (`mempred-seal-v2`) 中纳入全部递归源码校验；
  - 新增纯 AST 事实提取器 `source_inspect.py`（同时支持 `modeling_*.py` 与训练脚本），升级 `safetensors_check.py` 支持张量清单抽取与逐张量形状校验。
- **重写源码驱动型 Skill 与多架构基准**：
  - 更新 [SKILL.md](skills/npu-memory-modeling/SKILL.md)、[source_to_graph_guide.md](skills/npu-memory-modeling/references/source_to_graph_guide.md)、[framework_profiles.md](skills/npu-memory-modeling/references/framework_profiles.md) 与 3 份不同架构 JSON 示例（Qwen2.5-0.5B、DeepSeek MLA+MoE、torchvision ResNet50）；
  - 纯源码零特判版在 12 组开源稠密 910B2 Held-Out 上实现 **6/6** 参数一致、**`1.01%` 总体 MAPE**（Offload **`1.42%`**），且通过通用 IR 精确复现 Ascend ResNet50（`89.96 MiB` init / `449.66 MiB` peak @ `adam._foreach_sqrt:fc.bias`，`0.00%`）。

## 2026-12-02

- 在 [前人工作](docs/前人工作.md) 补充离线峰值位置与时间线预测路线调研（Calculon、OpenXLA `BufferAssignment`/JAX AOT、PyTorch `FakeTensorMode` + `FSDPMemTracker`/`sac_estimator`、xMem，以及昇腾 MindSpore DryRun/SOMAS 与 `msMemScope` 的适用边界）。
- 新增公开昇腾 `torch_npu` 快照的离线静态计算图 + 张量存活分析实验（[实验记录](experiments/2026-12-02-ascend-snapshot-graph-demo/README.md) 与 [对账证据](evidence/2026-12-02-ascend-snapshot-graph-demo/comparison.json)）。

## 2026-11-05

- 将飞书第 2.2 节整理到主文档，明确七项静态占用的计算输入、分片与共享规则。
