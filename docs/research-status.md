# 显存建模研究现状

调研日期：2026-11-03。本文整理论文、官方文档和项目仓库，不将不同测试集的误差直接作为方法排名。未在本轮本机复现这些预测器。

## 研究目标

给定模型结构、精度、框架和运行策略，预测每个 rank 的设备内存峰值、分项占用、峰值发生阶段，以及配置是否存在 OOM 风险。

通常无需读取权重数值；结构、张量形状、dtype、训练状态和执行语义才是主要输入。参数总量可以估算模型状态规模，完整峰值还受到输入长度、microbatch、重计算和并行调度的影响。

当前已有明确场景内的高精度估计器；跨模型结构、框架版本和设备迁移仍是研究问题。2026 年的比较研究直接讨论了硬件依赖、集成成本、未见模型泛化和数据漂移问题。[GPUMemNet 及方法比较](https://arxiv.org/abs/2602.17817)

## 代表工作

| 工作 | 方法和支持范围 | 论文或项目报告的结果 | 阅读时关注 |
|---|---|---|---|
| [DNNMem，FSE 2020](https://www.microsoft.com/en-us/research/publication/estimating-gpu-memory-consumption-of-deep-learning-models/) | 分析计算图、存活张量和框架运行时；验证 TensorFlow、PyTorch、MXNet | 在 5 个代表模型及不同超参数下验证 | 图级存活分析与运行时开销如何组合 |
| [LLMem，IJCAI 2024](https://www.ijcai.org/proceedings/2024/0699) | LLM 微调；分析单卡、多卡、分片参数聚合和 TP 等路径 | 单卡误差最高约 1.6%；十亿参数以上模型的多卡平均误差约 3.0% | 实验基于 Colossal-AI、PyTorch 和 V100；框架内存管理和 lm_head 单独处理 |
| [4D Parallelism Memory Estimator，2024](https://arxiv.org/abs/2411.06465) | 为 Llama 推导模型状态与激活公式，覆盖 DP、TP、PP、CP，考虑 SP | A100/H100 共 454 组实验中，估计值不超过容量 80% 的配置均未 OOM | 临时缓冲和碎片不在核心公式中，以实验考察余量；80% 是其测试集观察 |
| [VeritasEst，2025](https://arxiv.org/abs/2504.03887) | 在 CPU 侧执行动态分析，预测训练峰值，无需访问目标 GPU | 摘要报告在 CNN 实验中相对基线降低预测误差和估计失败概率 | 需要执行模型；尚不能由 CNN 结果推断复杂分布式 LLM 的能力 |
| [GPU Memory Prediction for Multimodal Model Training，SAA 2025](https://arxiv.org/html/2512.07853v1) | 解析视觉、投影和语言模块，按权重、梯度、优化器、激活分解 | LLaVA-1.5 7B、H100、DeepSpeed ZeRO-2；两组设置平均 MAPE 为 13% 和 8.7% | 冻结模块与可训练模块的差异；验证范围集中，融合和参数高效微调列入后续工作 |
| [GPUMemNet 及方法比较，EuroMLSys 2026](https://arxiv.org/abs/2602.17817) | 比较解析公式、FakeTensor、机器学习预测；公开数据与工具 | 观察到未见层类型、模型架构、软件变化带来的误差和支持问题 | 部分结果使用显存区间分类，不应当解读为连续数值预测精度；实现尚未覆盖模型/流水并行 |
| [MemX，2026-10-30 预印本](https://arxiv.org/abs/2610.41525) | 少量 profiling、双输出 XGBoost 和配置搜索，联合考虑耗时、峰值和卡间均衡 | 基于 Megatron-LM，在两个异构集群上验证；摘要报告预测 MAPE 12.17% | 该摘要数字不直接作为显存单项误差；区分实测集群和扩规模模拟，复核独立验证划分 |

LLMem 公开代码：[taehokim20/LLMem](https://github.com/taehokim20/LLMem)。其代码基于 Colossal-AI，复现时应锁定对应版本，不预设可直接支持当前所有框架。

## 方法路线

### 解析公式

从权重、梯度、优化器和激活出发，再加入分片、复制、聚合和重计算规则。速度快、解释明确，适合搜索大量配置。LLMem 和 4D estimator 是直接参考。

### 图分析与生命周期

追踪存储创建、共享、保留、释放和复用，求同一时刻的总量。DNNMem 展示图分析路线，VeritasEst 展示 CPU 动态分析路线。建模时要区分张量对象与底层 storage，并考虑框架外分配。

### 实测标定与学习预测

用部分配置的 profiling 预测其他配置，常与自动并行搜索结合。MemX 是近期例子。标定数据、独立验证数据、模型版本和设备版本应分别记录，避免把对标定点的复现称为泛化能力。

## 工程工具

### SimuMax

[项目仓库](https://github.com/MooreThreads/SimuMax) 的输入分为 `model`、`strategy`、`system`。提供计算、通信、显存和流水行为建模，可输出吞吐、峰值、trace 和内存快照，也提供配置搜索。

公开说明覆盖 Dense/MoE、TP/PP/EP/CP/SP、ZeRO-1、重计算与 MLA 等特性。其 [公开验证表](https://github.com/MooreThreads/SimuMax/blob/main/docs/FULL_RESULTS.md) 中，B200 Dense、MoE 和长上下文 CP 测试的显存误差绝对值约在 0.06%～1.38%。这些数字仅代表该公开测试集，复现时仍需检查版本、统计口径和配置。

### DeepSpeed

[官方 Memory Requirements](https://deepspeed.readthedocs.io/en/latest/memory.html) 提供 ZeRO-2/3 的模型状态估算 API，可输入参数量、最大层参数量、设备数和 offload 配置。输出参数、梯度和优化器状态需求；激活和中间计算临时显存还需另算。

### Megatron Bridge

[官方估算器文档](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/main/docs/training/memory-estimator.md) 提供最重 GPU 分片上的模型状态与激活估算，并包含 MoE 相关规则。明确未覆盖 allocator 碎片、kernel workspace、NCCL 缓冲、CUDA Graph 缓冲、路由不均衡等因素。

### Hugging Face Accelerate

[`accelerate estimate-memory`](https://huggingface.co/docs/accelerate/usage_guides/model_size_estimator) 利用 `meta` device 构建模型，不必下载完整权重，即可估计模型大小和基础训练存储，适合容量初筛。

## 推理与昇腾

推理需加入 KV cache、请求长度分布、并发、量化和图捕获。vLLM 会按配置预分配缓存，预测“申请的缓存容量”与“当前请求实际使用量”是不同目标。[vLLM 官方优化说明](https://github.com/vllm-project/vllm/blob/main/docs/configuration/optimization.md)

昇腾已有两个直接相关入口：

- [MindSpeed Auto Tuning](https://www.hiascend.com/document/detail/zh/Pytorch/600/modthirdparty/asdevguide/mindspeed_0059.html)：基于 profiling 黑盒建模，搜索并行、microbatch 和重计算等配置，支持小规模采样推测较大规模配置。
- [MindStudio msModeling](https://mindstudio-docs-2610.readthedocs.io/zh-cn/latest/msmodeling/)：面向推理，拦截 PyTorch 计算图并使用设备画像仿真，输出算子性能分解、内存占用、shape 和 trace，支持服务化配置寻优。

## 本仓库的研究判断

以下是基于上述材料的研究方向判断，尚未作为本仓库的实验结论：

1. 在框架实际执行语义下预测每卡峰值，并能解释峰值处的存储构成，比单独计算模型状态更接近使用需求。
2. 并行调度、预取、通信缓冲与跨流延迟释放，需要和张量生命周期共同建模。
3. 昇腾侧可重点研究融合算子 workspace、HCCL 缓冲、内存复用及通算重叠的影响。
4. 跨配置、跨版本独立验证，以及未知项的明确输出，是比较估算器时的重要维度。

优先阅读顺序：LLMem → 4D estimator → SimuMax 实现和验证 → GPUMemNet 方法比较 → 昇腾相关能力。
