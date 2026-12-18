# NPU / GPU 显存建模（Agent Skill + 模型无关 `mempred` v2 预测引擎）

本仓库是**零经验系数 / 零硬编码模型模板 / 零实测标定**的离线 GPU/NPU 训练与推理显存预测系统，职责严格切分为两部分：

1. **模型侧（100% 源码驱动，工具不硬编码任何模型结构）**：
   - Agent 直接阅读开源模型的 `config.json`、`modeling_*.py` 与可选 `.safetensors` 头文件，逐行构造模型无关的 `ModelGraphSpec`（JSON 或 Python `ModelGraphBuilder`）。
   - 遇到新架构、新算子、自定义 Kernel 或不同版本 `transformers` 源码，直接在计算图 IR 中使用 PyTorch ATen 原语或 `custom_op` 表达，无需改动预测工具代码。
2. **框架侧（Agent 核验源码，程序执行存储事件）**：
   - 新框架用 `framework_profile: "custom"`。Agent 核对版本、封装代码、实际配置及生效分支，用 `RuntimeSpec` 声明放置规则，再用 `FrameworkSpec` 描述聚合、拷贝、复用、释放和梯度交接。详见 [Skill 操作指南](skills/npu-memory-modeling/references/framework_program.md)。
   - 未指定框架不再默认使用 FSDP2。复现旧基线时显式选择预设。仅提供旧 `RuntimeSpec` 时，报告会标明采用的预设调度假设。
   - **彻底移除**经验 `reserved` 倍率、实测残余常数（`base_runtime_bytes` 默认 `0`）与个案特判。

每卡逻辑显存（`allocated`）峰值取同一时刻所有存活存储的总和的最大值。对分配器保留量（`reserved`）仅给出下界，在 `unknown_items` 中说明碎片和厂商库工作区等未建模项。

每次预测都会检查输入依据和部分存储行为。用 [check-framework 的跨函数检查](skills/npu-memory-modeling/references/framework_program.md) 查看未跟踪的调用和复制时可能产生的临时张量。旧配置请按[事实核验说明](skills/npu-memory-modeling/references/fact_pipeline.md)重新提取，逐项复核问题及后端算子的精度。

前、反向可分别预取后续 `k` 个包装单元。单副本下如需保留归约分片到反向结束，须显式声明运行时规则。具体语义和验证边界见[显存建模](docs/显存建模.md)。

## 快速上手（Skill 入口脚本 & CLI）

### 通用配置寻优

[搜索算法](src/mempred/optimizer.py)只改变训练配置。Python 入口 `optimize_configurations(fixed, space, predict)` 每次给 `predict(config)` 传入固定需求和一组候选值，接收所有进程、所有事件中的最大显存字节数。可以直接接入由 Agent 根据源码构图的预测函数。内置入口 `search_configurations` 另提供自动选参、静态剪枝、按峰值归因排队和方案导出。

单次预测和搜索使用相同的模型与训练配置。输入全局计算图即可，内置并行规则会生成本地形状和通信事件。支持的简单模型还可直接传 `--model-source model.py --signature signature.json`，由引擎静态读取源码。签名需指明训练损失 `loss` 为 `square_mean_loss` 或 `cross_entropy`，后者另给整数标签形状 `labels_shape`。复杂模型由 Skill 根据源码构图一次。

```bash
python skills/npu-memory-modeling/scripts/predict_memory.py search --model-graph skills/npu-memory-modeling/examples/deepseek_mla_moe_4l_graph.json --cards 4 --auto --budget 12 --export-dir outputs/moe-plans --out outputs/moe-search.json
python skills/npu-memory-modeling/scripts/predict_memory.py predict --model-graph outputs/moe-plans/minimum/graph.json --plan outputs/moe-plans/minimum/plan.json --out outputs/moe-prediction
```

`--auto` 根据模型结构扩展搜索空间，默认试算 32 个成功候选。用 `--allow-offload` 纳入 CPU 卸载。查看报告中的 `complete` 和 `stop_reason`。未搜完时仅报告已评估的最优解。单次预测还可以给原始图、原始计划、`--global-batch` 和 `--options`，后者读取某个候选的 `choice` 对象。详见[统一配置与并行推导](docs/显存建模.md#按峰值归因搜索训练配置)。

### 只给模型和卡数时

例如用 8 张昇腾卡训练 Qwen3-32B，可直接在仓库根目录运行下面的离线搜索。默认使用[官方模型配置](https://huggingface.co/Qwen/Qwen3-32B/blob/main/config.json)中的结构尺寸，假定单机、序列长度 2048、全局批量 8、BF16 全量因果语言模型训练、普通注意力和融合 AdamW。下例允许 CPU 卸载。已知主机预算时增加 `--host-capacity-gib`，已知每卡逻辑分配预算时增加 `--capacity-gib`。搜索无需下载权重。

```bash
python skills/npu-memory-modeling/scripts/search_qwen3.py --cards 8 --allow-offload --out outputs/qwen3-search
```

上例只搜索示例训练脚本可表达的配置。加 `--auto --budget 12` 可使用通用搜索空间，超出训练脚本能力的方案只导出预测图和计划，并标明 `launcher_compatible=false`。

查看 `search.json` 和三个推荐目录 `minimum`、`no_offload`、`balanced`。相同配置可以同时入选，缺少可行解的目录不会生成。均衡方案按操作次数估计额外开销，吞吐待实测。其他无偏置、非共享权重的稠密 Qwen3 可传 `--model-config`。已有训练材料可传 `--evidence-root DIR --config train.json --trainer train.py --entry train`。运行前对照[支持范围](docs/显存建模.md#按峰值归因搜索训练配置)检查未识别的训练选项。

下面是单机训练示例，需在目标机器准备 PyTorch 2.10、对应 torch_npu 和 CANN、Transformers 4.57.1、safetensors、本地 Hugging Face 权重目录和已分词的连续小端 int64 文件。每个样本取序列长度加一的 token，按一位错开生成标签。请按任务设置学习率、更新次数和新的分布式检查点目录。先用普通 Python 代替 `torchrun --standalone --nproc-per-node=8` 并追加 `--check-only` 可离线检查配置和数据长度。训练入口尚未在目标 NPU 上验证。

```bash
torchrun --standalone --nproc-per-node=8 skills/npu-memory-modeling/scripts/train_qwen3.py --job outputs/qwen3-search/no_offload/train.json --weights ./Qwen3-32B --tokens ./tokens.bin --steps 10 --lr 1e-5 --save outputs/checkpoint-10
```

### 已有计算图时

给定训练计算图和卡数，用 `search` 搜索单卡峰值最低的配置。以下命令在仓库根目录执行。

```bash
python skills/npu-memory-modeling/scripts/predict_memory.py search --model-graph skills/npu-memory-modeling/examples/qwen25_0.5b_graph.json --cards 4 --out outputs/search.json
```

默认保持全局批量、模型、序列长度和精度不变。需要指定训练方案时传 `--plan`。可用 `--global-batch 8 --space configs/search/four-card.json` 试算包含 CPU 卸载的组合。用 `--budget 12` 限制成功试算次数，`--capacity-gib` 设置每卡 allocated 预算。默认跑完定义的搜索空间。结果文件须为新路径。可用 `--export-dir outputs/solutions` 导出各推荐方案的计算图和预测计划，供 `predict` 复核。通用计算图仍需适配实际训练器。搜索报告包含假设、未覆盖项、逐卡峰值和候选排序，按[搜索范围与验收说明](docs/显存建模.md#按峰值归因搜索训练配置)解读。

预测使用[统一流程](docs/显存建模.md#统一预测流程)。`predict` 可直接接收原始配置和源码，也可用 `--facts` 复用校验过的索引。预设和自定义框架都会检查调用链、报告假设并试算可能改变峰值的因素。材料不全时仍可按已提供的计划计算，已知事实冲突会报错。缺少公开实现时先查对应版本，预测本身不联网。可按下例运行，再查看 `prediction_summary.json` 中的 `framework_profile.audit.review_queue`。

```bash
python skills/npu-memory-modeling/scripts/predict_memory.py predict --evidence-root skills/npu-memory-modeling/examples --config demo_train_args.json --source demo_trainer.py --model-graph skills/npu-memory-modeling/examples/qwen25_0.5b_graph.json --plan skills/npu-memory-modeling/examples/demo_plan.json --framework-spec skills/npu-memory-modeling/examples/demo_framework.json --out outputs/demo-prediction
```

```bash
# 1. 纯 AST 离线提取开源 modeling_*.py 与训练脚本的客观结构事实（不执行代码）
python skills/npu-memory-modeling/scripts/predict_memory.py inspect-source \
  --model-source <path/to/modeling_xyz.py> [--train-script <path/to/train.py>]

# 2. 可选：从本地 .safetensors 头文件直接抽取张量清单骨架或校验手建清单
python skills/npu-memory-modeling/scripts/predict_memory.py extract-safetensors \
  --weights-dir <path/to/weights> --out manifest.json

python skills/npu-memory-modeling/scripts/predict_memory.py verify-manifest \
  --model-graph skills/npu-memory-modeling/examples/qwen25_0.5b_graph.json \
  --weights-dir <path/to/weights>

# 3. 计算静态常驻账本（Y1..Y7 + CPU）；加 --compact 可省略分组与逐项明细
python skills/npu-memory-modeling/scripts/predict_memory.py static \
  --model-graph skills/npu-memory-modeling/examples/qwen25_0.5b_graph.json \
  --plan skills/npu-memory-modeling/examples/sample_plan.json

# 4. 用合成训练器演示证据流程，不代表真实模型已核验。输出目录应为新目录。
mkdir outputs/skill-demo
python skills/npu-memory-modeling/scripts/predict_memory.py extract-facts \
  --evidence-root skills/npu-memory-modeling/examples --config demo_train_args.json \
  --source demo_trainer.py --out outputs/skill-demo/facts.json
python skills/npu-memory-modeling/scripts/predict_memory.py predict \
  --model-graph skills/npu-memory-modeling/examples/deepseek_mla_moe_4l_graph.json \
  --evidence-root skills/npu-memory-modeling/examples --facts outputs/skill-demo/facts.json \
  --plan skills/npu-memory-modeling/examples/demo_plan.json \
  --framework-spec skills/npu-memory-modeling/examples/demo_framework.json \
  --out outputs/skill-demo/deepseek

# 5. 非 Transformer CNN 静态账本与全量基准
python skills/npu-memory-modeling/scripts/predict_memory.py static --compact \
  --model-graph skills/npu-memory-modeling/examples/resnet50_graph.json \
  --plan skills/npu-memory-modeling/examples/resnet50_plan.json

pytest -v tests/
python benchmarks/run_heldout_dense_benchmark.py --out outputs/heldout-dense-benchmark
python benchmarks/run_public_snapshots.py --out outputs/public-benchmarks
```

## 开源与公开实测验证摘要（零经验常数）

- **12 组独立开源稠密模型 910B2 Held-Out（`Qwen2.5-0.5B/7B`、`Qwen3-0.6B`、`SmolLM2-360M`、`TinyLlama-1.1B`、`Mistral-7B-v0.3`）**：
  - 结构参数量 **6/6** 逐元素一致。核对快照并修正 FSDP2 生命周期后，原 12 组样本复跑的 `allocated` MAPE 为 **0.81%**（单卡 1.14%、4 卡纯 NPU FSDP2 0.19%、4 卡 CPU Offload FSDP2 0.12%）；
  - 快照触发算子命中 **12/12**，阶段计数器命中 **11/12**。这是已查看样本的回归结果，不是新的盲测。
- **公开快照（非 Transformer + Transformer）**：
  - Ascend ResNet50 通过通用计算图 IR（`conv2d` + `batch_norm2d` + `relu(inplace)` + `pytorch_2.x_single`）精确复现初始化 `89.96 MiB`（`0.00%`）与全局峰值 `449.66 MiB`（`0.00%` @ `adam._foreach_sqrt:fc.bias`）。

## 仓库导航

| 目录 / 文件 | 职责 |
|---|---|
| [.agents/skills.json](.agents/skills.json) | Antigravity Workspace Skill 清单注册 |
| [skills/npu-memory-modeling/](skills/npu-memory-modeling/SKILL.md) | 源码驱动型 Agent Skill 说明、CLI 入口、源码构图指南、框架 Profile 参考与多架构示例 |
| [src/mempred/](src/mempred/__init__.py) | 模型无关核心引擎：静态账本、计算图 IR/ATen 原语、版本化框架运行时、AST 提取、`safetensors` 校验、安全快照回放与封存 |
| [benchmarks/](benchmarks/model_recipes.py) | 基于公开模型源码构建的计算图配方与 910B2/公开快照对账脚本 |
| [configs/](configs/README.md) | 开源模型配置与纯净框架 `TrainingPlan` 配置 |
| [docs/mempred_design.md](docs/mempred_design.md) | `mempred` v2 架构设计文档 |
| [tests/](tests/) | 单元测试、IR/AST/safetensors 测试、公开快照测试、Held-Out 精度门禁与 Skill 契约测试 |

维护约定见 [AGENTS.md](AGENTS.md)，更新日志见 [CHANGELOG.md](CHANGELOG.md)。
