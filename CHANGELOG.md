# 更新记录

## 2026-12-22（七组独立复核盲测）

- [封存与复算](experiments/2026-12-22-review-blind/README.md)完成，七组均可复现。复核后有三组误差减小、四组增大。单列调用顺序和隐式反向预取对峰值的影响。

## 2026-12-22（封存前的源码复核）

- [复核清单](src/mempred/graph_review.py)绑定符号图、训练计划、来源摘要和逐项判断。预测与搜索标出草稿、待确认事项和候选变化。[回归测试](tests/test_graph_review.py)覆盖缺失证据、过期记录和候选复核。
- 补传自动建图实验的环境表。按框架源码识别词表并行投影与损失，并按注册路径拆分嵌套包装组。保留上一轮纯自动估算的封存结果。
- 移除实验脚本将普通梯度精度直接赋给主梯度的逻辑，保留显式配置和框架启动参数的推导结果。
- 复核清单逐项列出没有对应计算节点的包装注册路径，要求补图或说明未启用的依据，无法确认时保留为未决项。

## 2026-12-21（文本解码器源码建图）

- 新增[多层解码器建图](src/mempred/decoder_graph.py)。提取、单次预测和候选搜索共用符号图，保留源码摘要和需复核的聚合算子。
- 增加[跨入口和拒绝条件测试](tests/test_decoder_graph.py)，以及独立于预测 Skill 的[分组盲测和校验脚本](experiments/2026-12-21-decoder-blind/README.md)。
- MindSpeed 融合注意力支持 Ulysses 的前后向全互换，框架包装器有源码证据时按实际副本组选择网格维数。复测 144 组均完成第三步模拟，多卡仍有明显偏差。

## 2026-12-21（按框架源码推导分片与梯度存储）

- [源码布局分析](src/mempred/source_placement.py)识别 FSDP1 层和根包装、原始参数对齐，以及 DeepSpeed 不同阶段的梯度桶。缓存按相关函数及启动选项复用。
- 新增 ZeRO 和 Megatron Core 的执行路径。支持按证据选择 DeepSpeed 0.20.3，原有查询默认版本保持不变。预测与搜索均提供未知工作区改变峰值的最低增量。
- 新增[跨入口测试](tests/test_source_placement.py)及[多卡历史回放](experiments/2026-12-21-source-placement/README.md)。原始预测、快照和手工事件程序保持原样。

## 2026-12-21（框架执行规则与通信存储生命周期）

- 增加[执行规则依赖与覆盖检查](src/mempred/frameworks/execution.py)，规则随候选解析，记录生效来源、函数摘要、后端与版本。显式事件程序优先。
- 新增[源码检查](src/mempred/source_lifecycle.py)，识别受支持的补丁安装、模块预取注册和末次反向标记。允许已发起的聚合在反向消费，归约输入可由通信上下文跨微批次持有。原生默认调度保留。
- 增加[正反例与缓存检查](tests/test_framework_lifecycle.py)，对不同释放时机做整步试算。[历史快照复核](experiments/2026-12-21-framework-lifecycle/README.md)单列模型图修正与执行规则的影响。

## 2026-12-21（训练批量与预测一致性）

- 统一固定工作量的解析，区分省略累积次数与显式指定 1，修复搜索入口重新锁定旧配置的问题。新增[可调参数与跨入口回归](tests/test_prediction_consistency.py)。
- 修复带推断维度的视图重新载入，补充流水线微批次数和按副本数选择网格的源码检查。
- 完成[144 组历史快照回放](experiments/2026-12-21-prediction-consistency/README.md)，单列 Qwen4 近似图、四卡误差及仍需复核的配置。

## 2026-12-21（搜索接入统一预测）

- 两个寻优入口接收基准事实、各框架源码和固定训练需求。候选通过统一的静态下界和逐卡动态预测接口评分，按版本能力表生成参数选项。
- 增加源码事件、覆盖项、证据校验及候选配置导出。[对账测试](tests/test_search_prediction.py)覆盖源码修正、框架切换、容量剪枝和续搜。

## 2026-12-21（预测器公共接口）

- 增加[框架能力查询和两阶段预测接口](docs/显存建模.md#单次预测与搜索共用的接口)。单次预测与候选预测共用源码审核、静态账本和动态模拟。
- 保留原始事实和文件摘要，独立记录候选改动。切换框架时重新绑定目标证据，缺少必要规则时返回待补充项。
- 增加[合成配置回归测试](tests/test_prediction_context.py)，覆盖五个框架、逐进程峰值、源码变化与缓存隔离。

## 2026-12-21（FSDPTurbo 搜索）

- 将 FSDPTurbo v26.2.0 原生实现加入[固定版本搜索](docs/显存建模.md#按峰值归因搜索训练配置)。候选记录二维设备网格、独立专家分片和专家 FP32 归约。
- 增加五框架预算分配、合法性检查和[专家分片逐卡回放](tests/test_parallel_prediction.py)测试。

## 2026-12-21（源码推导进入主预测）

- 支持同文件子模块、辅助函数、静态重复和多头注意力视图。显式归一化算术、精度转换与 Dropout 进入前向和反向事件。
- 可识别的主梯度转换和本地注意力 Dropout 进入主预测，保留原输入、来源、假设及还原试算。增加[完整预测入口回放](experiments/2026-12-18-expanded-blind/replay_source_events.py)。

## 2026-12-21（按框架分配搜索预算）

- 多框架搜索先轮流试算，再依据各框架的最低预测峰值、近期降幅和候选预计收益分配预算。各框架分别积累参数反馈，保留全局和分框架推荐。
- 报告新增 `framework_allocation` 和逐次调度阶段。自动搜索跳过参数卸载已包含的重复优化器卸载组合。详见[搜索说明](docs/显存建模.md#按峰值归因搜索训练配置)。

## 2026-12-21（梯度存储和通信时序）

- 预测引擎追踪跨函数视图、切片和梯度转换，报告可能重复分配的 FP32 主梯度及其峰值影响。
- FSDP1 按扁平参数组计算分片和填充。支持常驻梯度分桶、分片优化器本地区间、异步通信持有与等待。自定义事件程序保留显式声明。
- 新增[存储与时序测试](tests/test_storage_semantics.py)，记录[既有方案回放](experiments/2026-12-18-expanded-blind/README.md)。

## 2026-12-21（分开预测与寻优入口）

- [显存峰值预测](skills/npu-memory-modeling/SKILL.md)负责给定配置的逐进程预测与归因，[训练配置寻优](skills/npu-memory-search/SKILL.md)负责按模型和算力约束比较候选。Qwen3 搜索和训练示例移入寻优目录，保留原命令入口。README 增加两条快速上手路径和获选方案复核示例。

## 2026-12-21（跨框架搜索）

- 单次预测和搜索共用按框架、版本、策略索引的规则表。新增 `framework-baselines` 查询命令，报告记录参考源码、继承关系与待核实项，续搜校验规则快照。

- 新增 `framework` 搜索轴。PyTorch、DeepSpeed、Megatron Core 和 MindSpeed Core 各固定一个版本，联合选择框架、分片策略和实现选项。保留每个框架的已评估最优方案，支持导出和续搜。Megatron Core 与 MindSpeed 共享近似存储规则，后者另可比较融合 RMSNorm。

## 2026-12-21（分片策略搜索）

- 通用多卡搜索把 `sharding_strategy` 作为独立变量。候选联动选择内置框架规则、分片组和预取设置，支持策略白名单，保留单次预测重放。四卡样例覆盖 DDP、FSDP1、FSDP2、混合分片与 ZeRO 1–3。软件版本不参与寻优。

## 2026-12-21（模型配置与源码联合解析）

- 将按层展开、共享权重、归一化、卷积、专家与跨文件投影工厂的参数推导合入 `inspect-source`。支持原始配置与覆盖项合并，区分初始化精度与检查点加载策略。[全量回归](experiments/2026-12-21-model-source-sweep/README.md#正式入口对照)直接核对工具输出，保留历史手工图的精度差异。

- 增加独立的 [PyTorch meta 参数核对实验](experiments/2026-12-21-model-source-sweep/README.md#用实际构造器核对参数)，区分声明公式复算、人工图回归和构造器输出。记录 Qwen4 精简配置遗漏与 DeepSeek V4 初始化精度差异。实验结果仅保存在验证目录。

- 支持直接读取模型 JSON，与 Python 源码逐项核对，输出字段引用、候选层形状和待复核位置。建图、预测和搜索共用同一份模型配置，校验配置冲突，记录来源和分支选择。
- 完成 [144 组训练前输入的源码检查](experiments/2026-12-21-model-source-sweep/README.md)，按配置和源码去重统计 40 个模型的权重形状推导范围，单列无可识别声明的样本。
- 解析配套配置类及训练脚本中的显式选择，沿构造调用传递参数，保留多组形状、分支证据和模态边界。专家矩阵和 Megatron 工厂调用单独复核，见[同批修复后复测](experiments/2026-12-21-model-source-sweep/README.md#修复后复测)。

## 2026-12-18（框架生命周期与局部精度）

- 补充缺证 ACLNN 分支的条件推断、专家模块归约精度、主梯度独立存储和 ZeRO-1/2 更新前释放。增加 FSDP1 预设、DDP 桶视图识别、FSDP2 共享组最后使用检查及输入一致性报告。
- [回放记录](experiments/2026-12-18-expanded-blind/README.md#四类通用修复后的回放)保留原盲测结果，分列原程序回放与替代策略试算。Skill 只包含建模方法和输入示例。

## 2026-12-18（104 例扩大独立盲测对账与归因）

- 完成 [104 例扩大独立盲测](experiments/2026-12-18-expanded-blind/README.md) 对账与 10 个重启子智能体的全量防泄漏审计（0 例暴露）。严格核验口径（90/104）MAPE 为 3.598%、中位 APE 为 0.973%；全量密码学封存口径（104/104）MAPE 为 4.266%、中位 APE 为 1.629%（26 例单卡配置 MAPE 0.456%）。
- 完善并运行 [score_expanded.py](experiments/2026-12-18-expanded-blind/score_expanded.py)，修复 R7/R8 包摘要覆盖并保存双重口径与分层对账成果至 [2026-12-18-expanded-blind](evidence/2026-12-18-expanded-blind/report.md)；汇总并定位了 ACLNN 派发开关缺省、MindSpeed FP32 `main_grad`、DeepSpeed ZeRO-1/2 更新前梯度清理、FSDPTurbo 专家分片局部 `reduce_dtype=fp32` 覆盖以及无内置 `FSDP1` 预设等 6 类通用原因，保留原始盲测结果未改写引擎与测试。

## 2026-12-18（存储引用与峰值复核）

- [源码核验](docs/显存建模.md#动态存储的源码核验)增加缺行补读、跨函数引用追踪和网格维数检查。原生 FSDP2 按通信组持有关系释放分片，支持广播视图与反向求和。
- 预设与事件程序都复核生命周期，单列与算子临时量重叠时的联合影响。[封存后回放](experiments/2026-12-18-high-peak-blind/README.md#修复后回放)与原盲测分开记录。

## 2026-12-18（统一配置预测与自动寻优）

- [配置搜索](docs/显存建模.md#按峰值归因搜索训练配置)增加拓扑预筛、按预测峰值变化更新优先级、按需补规则的回调和报告续搜。历史预测可复用，调整优先级不参与剪枝。

- 提取[只接收训练配置的搜索接口](src/mempred/optimizer.py)，复用不变的图变换，区分约束冲突和暂时无法预测的候选。单次预测和搜索共同解析 `cp_comm_type`，记录 K/V 交换规则来源。识别 MindSpeed 的 `--context-parallel-algo`，将尚未建模的算法列入待处理项。
- 单次预测与搜索共用[配置变换](src/mempred/configuration.py)和[并行推导](src/mempred/parallel.py)。移除搜索器专有的 TP、CP 通信节点前置检查，补充本地视图、通信生命周期、专家投影分片及形状校验。
- 通用入口支持自动搜索、源码与签名输入、单个候选重放。增加[逐卡事件与峰值一致性测试](tests/test_parallel_prediction.py)。模型训练入口兼容性单独标记，未做多卡真机验证。

## 2026-12-18（训练配置搜索与导出）

- [配置搜索](docs/显存建模.md#按峰值归因搜索训练配置)加入目标能力约束、主机预算、逐卡常驻下界剪枝、并行与算子候选、三种推荐和可复核配置导出。
- 新增[稠密 Qwen3 规划入口](skills/npu-memory-modeling/scripts/search_qwen3.py)与[单机训练入口](skills/npu-memory-modeling/scripts/train_qwen3.py)。已做离线搜索与配置检查，未做目标 NPU 训练或性能验证。

## 2026-12-18（预测、源码覆盖和算子分配）

- 完成 [33 例高峰值盲测逐例对账](evidence/2026-12-18-high-peak-blind/report.md)，核验预测包、封存摘要和实测配置，记录 [Kimi-K2 临时量与 MiniMax-M2.5 归约分片的生命周期](experiments/2026-12-18-high-peak-blind/README.md)。

- 将[历史验证记录](evidence/2026-12-18-validation-archive/validation_matrix.md)移出预测 Skill，断开历史基准入口和间接答案链接。旧验证记录仅供封存后对账。增加预测包文件清单、内容摘要、链接范围和命令隔离测试。
- 修正工作区回退量比较、批量推导、符号精度和示例脚本工作目录。区分仅依赖函数名的候选与有来源的调用入口，明确自定义放置方案采用的调度。

- 修复关键词参数注册钩子时遗漏回调内临时分配的问题，保留注册条件并标出无法解析的回调，见[源码检查测试](tests/test_semantic_audit.py)。
- [统一预测流程](docs/显存建模.md#统一预测流程)移除预测模式开关，合并源码索引，记录未核实输入、调用覆盖和逐项峰值变化。重新提取旧事实文件。封存格式更新为 `mempred-seal-v3`。
- 反向存储可按回调延迟释放。共享梯度支持两种累加实现。补充 CANN 9.2.0 和 9.3.0 的条件性嵌入反向分配及按签名复用工作区的接口，增加[离线回归测试](tests/test_prediction_review.py)。

## 2026-12-17（训练配置搜索）

- 新增 `search` 和 `search_configurations`，固定全局批量，根据最坏时刻的存活分项安排试算顺序，按所有 rank 和所有模拟事件的最高 allocated 排名。支持有限空间完整遍历、试算次数限制、每卡容量筛选和逐项假设报告。
- 增加[四卡搜索空间](configs/search/four-card.json)与[穷举对照测试](tests/test_search.py)。修正低精度嵌入层未指定后端行为时的提示，明确当前省略项及其条件。

## 2026-12-17（算子临时分配与峰值）

- 增加[单卡分配轨迹回放实验](experiments/2026-12-17-cann-impact/README.md)，记录 137 组 rank 0 配置及 40～50 GiB 区间的逐卡证据。实验用于事后归因，不参与预测。
- 在[主文档](docs/显存建模.md)记录统一预测、源码覆盖检查、逐项假设和后端分析的设计。预测引擎和命令行尚未切换。

## 2026-12-17（跨函数显存核验）

- 新增有界的 Python 调用分析和 `copy_temp` 复制事件。严格预测会拦截未处理的复制临时量、源目标元素数不符、从未执行的临时量规则。保留未追踪调用、分支条件和排除理由。
- 增加原始输入清单校验、图维度与配置对照、逐项问题复核及低精度嵌入层反向累加依据检查。旧事实文件需重新提取。迁移方法见[事实核验说明](skills/npu-memory-modeling/references/fact_pipeline.md)。
- 峰值存活对象增加创建、末次使用事件及分配备注。新增合成错误注入测试，不据此推断真机精度。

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
- 触发栈核对区分 `foreach_reduce` 内的精度转换和归约缓冲分配。原样本复跑及未对齐阶段见[验证记录](evidence/2026-12-18-validation-archive/validation_matrix.md)。

## 2026-12-16（多步预取与归约分片生命周期）

- 前、反向按不同包装单元分别预取，支持深度大于 1；单副本可显式保留归约分片至反向结束，不产生跨副本 AllReduce。
- 修正流水线先填充后排空（`fill_drain`）倒序反向时的末次回调，以及原地清零时静态梯度账本与动态存储不一致的问题。
- 计算图新增 `repeat` + `blocks` 交错展开；`static --compact` 同时省略 `entries` 和 `group_bytes`。
- [验证记录](evidence/2026-12-18-validation-archive/validation_matrix.md) 分列原始盲测和事后复跑，未将缺少源码验证的框架假设设为默认值。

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
