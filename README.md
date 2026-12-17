# NPU / GPU 显存建模（Agent Skill + 模型无关 `mempred` v2 预测引擎）

本仓库是**零经验系数 / 零硬编码模型模板 / 零实测标定**的离线 GPU/NPU 训练与推理显存预测系统，职责严格切分为两部分：

1. **模型侧（100% 源码驱动，工具不硬编码任何模型结构）**：
   - Agent 直接阅读开源模型的 `config.json`、`modeling_*.py` 与可选 `.safetensors` 头文件，逐行构造模型无关的 `ModelGraphSpec`（JSON 或 Python `ModelGraphBuilder`）。
   - 遇到新架构、新算子、自定义 Kernel 或不同版本 `transformers` 源码，直接在计算图 IR 中使用 PyTorch ATen 原语或 `custom_op` 表达，无需改动预测工具代码。
2. **框架侧（Agent 核验源码，程序执行存储事件）**：
   - 新框架用 `framework_profile: "custom"`。Agent 核对版本、封装代码、实际配置及生效分支，用 `RuntimeSpec` 声明放置规则，再用 `FrameworkSpec` 描述聚合、拷贝、复用、释放和梯度交接。详见 [Skill 操作指南](skills/npu-memory-modeling/references/framework_program.md)。
   - 未指定框架不再默认使用 FSDP2。复现旧基线时显式选择预设。仅有旧 `RuntimeSpec` 的自定义方案必须显式允许假设，报告标为情景估算。
   - **彻底移除**经验 `reserved` 倍率、实测残余常数（`base_runtime_bytes` 默认 `0`）与个案特判。

核心分解：**`每卡峰值 = 常驻静态底座 (Y1..Y7) + 计算图内/图外运行时事件瞬时动态`**，以每卡逻辑 `allocated` 字节为精确预测口径，对 `reserved` 仅给出物理下界（`>= allocated`）并在 `unknown_items` 明示碎片与厂商库工作区等未建模项。

前、反向可分别预取后续 `k` 个包装单元。单副本下如需保留归约分片到反向结束，须显式声明运行时规则。具体语义和验证边界见[显存建模](docs/显存建模.md)。

## 快速上手（Skill 入口脚本 & CLI）

正式预测先走[事实提取与证据核验](skills/npu-memory-modeling/references/fact_pipeline.md)。`predict` 和 Python `run_prediction` 默认要求已提取的训练事实和复核过的框架程序。只传图和预设不再返回峰值。缺少公开实现时先查对应版本，`fetch-source` 可单独下载并记录结果；预测本身不联网。核验后仍需估算时，显式传入 `--allow-assumptions --source-lookup lookup.json --facts facts.json`。`sensitivity` 只做风险排序，不封存为正式预测。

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
python skills/npu-memory-modeling/scripts/predict_memory.py benchmark-heldout --out outputs/heldout-dense-benchmark
python skills/npu-memory-modeling/scripts/predict_memory.py benchmark-public --out outputs/public-benchmarks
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
