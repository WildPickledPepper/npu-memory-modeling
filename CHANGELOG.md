# 更新记录

## 2026-12-16

- 封装标准 Agent Skill 包 [npu-memory-modeling](skills/npu-memory-modeling/SKILL.md) 并通过 [.agents/skills.json](.agents/skills.json) 注册，提供零依赖入口脚本 `skills/npu-memory-modeling/scripts/predict_memory.py`、结构/图规则/验证矩阵参考文档与可执行示例。
- 落地独立零标定预测系统 [mempred](src/mempred/__init__.py)（设计文档见 [mempred_design.md](docs/mempred_design.md)）：
  - 支持精确注意力头数、Eager `SoftmaxBackward0`、单层 `experts.dw`/`mlp.dw`/`attn.dw` 拆分、`release_logits_before_backward`、`fine_grained` MoE FSDP2 wrap 与 PyTorch FSDP2 `post_backward` 异步 ReduceScatter 流重叠；
  - 集成离线 `safetensors` 头文件校验（`safetensors_check.py`）、白名单受限分配器快照回放（`snapshot_replay.py`）与 `seal.json` SHA-256 封存。
- 完成 19 组昇腾 910B2 与公开快照验证：Qwen4 7 组 **7/7** 位置命中、**MAPE `0.99%`**；12 组独立稠密 Held-Out **6/6** 参数一致、**12/12** 触发算子命中、总体 **MAPE `1.12%`**（Offload **2.09%**）。

## 2026-12-02

- 在 [前人工作](docs/前人工作.md) 补充离线峰值位置与时间线预测路线调研（Calculon、OpenXLA `BufferAssignment`/JAX AOT、PyTorch `FakeTensorMode` + `FSDPMemTracker`/`sac_estimator`、xMem，以及昇腾 MindSpore DryRun/SOMAS 与 `msMemScope` 的适用边界）。
- 新增公开昇腾 `torch_npu` 快照的离线静态计算图 + 张量存活分析实验（[实验记录](experiments/2026-12-02-ascend-snapshot-graph-demo/README.md) 与 [对账证据](evidence/2026-12-02-ascend-snapshot-graph-demo/comparison.json)），对账 `Ascend/msinsight` 公开 `snapshot_1768383987920985470.pkl` 的 `allocated` 曲线：全局峰值准确命中 `Adam._multi_tensor_adam`（`449.66 MiB`，相对误差 `0.00%`），并生成阶段对齐双曲线对比图 `curve_comparison.html`。

## 2026-11-05

- 将飞书第 2.2 节整理到主文档。明确七项静态占用的计算输入、分片与共享规则，并对接 A3 逐卡采样。

## 2026-11-04

- 主文档统一用“占用”表述用量，用“内存块”指实际分配和共享的空间。
- 统一主文档的显存用量术语为“占用”，七项因变量均按各类常驻对象的实际占用表述。
- 恢复第 2.3 节的十二类影响因素总览表，逐行对应第 2.2 节的容量分项。第 2.6 节采用正文和独立公式。
- 明确第 2.3 节的影响因素是自变量 X，第 2.2 节的七项每卡静态存储容量是因变量 Y。总量由各分项加总。
- 将静态因素及解析模型改为正文和独立公式。把建模待定标在对应公式旁，注明候选计算路径及当前条件式。
- 写出静态显存解析模型 v0.1：定义独立存储求和与稠密特例，展开十二类变量的形状、状态生成、编码、分片、放置、共享及补齐规则。
- 列出 16 组相互影响、U01–U11 待确认项及三个容量算例；核对算术与文档结构，真实设备验证尚未开展。

## 2026-11-03

- 下载并整理 16 篇公开论文 PDF 和 4 份估算模块官方资料，按显存预测、优化方法、框架与并行及工具资料分组；建立版本、来源与文件校验索引，AAMLA／LLMem++ 全文缺项明确记录。

- 静态覆盖表统一为“十二类静态因素为行、十二项前人工作为列”，单元格写具体配置名、默认/可选/上游示例值及固定设置，区分未列与待核实，暂不展开作用和计算过程；补查 GPUMemNet 的原始特征及采集配置。
- 明确当前任务为静态解析函数：先整理配置、公式和因素覆盖，直接求值容量；停止沿用 CPU 执行/模拟路线。后续验证使用实际算力上卡，对照真实显存；主文档移除大段 CPU 对照内容，原始辅助记录保留。
- 将静态建模整理为配置自变量、固定条件、存储规则与容量因变量的函数关系；提取 DeepSpeed、SimuMax、Megatron Bridge、四维并行论文、LLMem、Accelerate 的字段、默认值、原始示例及计算式，补充 FSDP2 规则与逐因素覆盖矩阵。保留已完成复现作为证据。
- 开始静态阶段复现：运行固定版本的 DeepSpeed 估算函数、SimuMax 原生接口和 Accelerate 接口；完成 8 个 CPU 训练配置、8 个 SimuMax 配置及 34 项诊断检查，记录存储视图、未注册辅助张量、梯度常驻性及固定状态公式的覆盖缺口。尚未验证真实设备、多卡放置或 FSDP。
- 主文档改按先静态、后动态两步组织，分别展开存储对象、影响因素、输入输出与验收；新增交界变量说明，明确模型状态容量与常驻基线的区别，分配器、环境及观测口径另列。
- 将五份研究说明合并精简为《显存建模》《前人工作》两份；主文档统一定义、术语、变量、口径和计划，前人工作保留详细来源、建模假设及支持范围。
- 新增影响因素与变量表，覆盖模型、任务、输入、精度、优化器、并行放置、框架执行、分配器、环境和口径；回查预测器覆盖，补充 FSDP 专用跟踪工具与待核实项。FSDP 作为更常用的优先核对方案，其他框架仍在范围内。
- 补充全分片数据并行（FSDP）的概念、执行过程、与普通数据并行及其他方案的区别，以及第一版静态建模需要记录的配置。
- 新增《显存建模入门与第一版静态显存定义》，整理本轮概念、统一术语、存储分项、影响因素、多卡分工与计算示例，补充公开来源。
- 建立显存建模仓库和阅读导航。
- 整理 DNNMem、LLMem、4D Parallelism Memory Estimator、SimuMax、多模态显存预测、GPUMemNet 和 MemX 的研究线索。
- 记录 DeepSpeed、Megatron Bridge、Accelerate，以及昇腾 MindSpeed Auto Tuning 和 msModeling 的工具覆盖范围。
- 建立建模口径、研究待办、论文笔记与实验记录模板。
- 确定文档、文献、代码、配置、实验和证据的目录职责。
