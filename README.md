# NPU / GPU 显存建模（Agent Skill + 模型无关 `mempred` v2 预测引擎）

本仓库是**零经验系数 / 零硬编码模型模板 / 零实测标定**的离线 GPU/NPU 训练与推理显存预测系统，职责严格切分为两部分：

1. **模型侧（100% 源码驱动，工具不硬编码任何模型结构）**：
   - Agent 直接阅读开源模型的 `config.json`、`modeling_*.py` 与可选 `.safetensors` 头文件，逐行构造模型无关的 `ModelGraphSpec`（JSON 或 Python `ModelGraphBuilder`）。
   - 遇到新架构、新算子、自定义 Kernel 或不同版本 `transformers` 源码，直接在计算图 IR 中使用 PyTorch ATen 原语或 `custom_op` 表达，无需改动预测工具代码。
2. **框架侧（按开源版本预设 + 可组合声明式 `RuntimeSpec`）**：
   - 常用分布式/优化器行为（如 `pytorch_2.10_fsdp2`、`pytorch_2.x_single`、`pytorch_2.x_ddp`、`deepspeed_zero1/2/3`）沉淀为预置 `RuntimeSpec` 配置；
   - 遇到未内置框架（FSDP1、Accelerate、Megatron/MindSpeed、局部 TP、自定义流水线/通信桶）时，Agent 可通过 `"framework_profile": "custom[:name]"` 与 `RuntimeSpec`（`ShardingRule`、`ResidentBufferSpec`、`CustomRuntimeHook` 等）直接以 JSON 组合表达，无需修改工具源码；
   - **彻底移除**经验 `reserved` 倍率、实测残余常数（`base_runtime_bytes` 默认 `0`）与个案特判。

核心分解：**`每卡峰值 = 常驻静态底座 (Y1..Y7) + 计算图内/图外运行时事件瞬时动态`**，以每卡逻辑 `allocated` 字节为精确预测口径，对 `reserved` 仅给出物理下界（`>= allocated`）并在 `unknown_items` 明示碎片与厂商库工作区等未建模项。

前、反向可分别预取后续 `k` 个包装单元。单副本下如需保留归约分片到反向结束，须显式声明运行时规则。具体语义和验证边界见[显存建模](docs/显存建模.md)。

## 快速上手（Skill 入口脚本 & CLI）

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

# 4. 运行模型无关计算图 + 版本化框架运行时预测，并导出排序算子表、HTML 曲线与 SHA-256 封存
python skills/npu-memory-modeling/scripts/predict_memory.py predict \
  --model-graph skills/npu-memory-modeling/examples/deepseek_mla_moe_4l_graph.json \
  --plan skills/npu-memory-modeling/examples/sample_plan.json \
  --out outputs/skill-demo-deepseek

# 5. 运行非 Transformer CNN 示例（torchvision ResNet50）与全量基准
python skills/npu-memory-modeling/scripts/predict_memory.py predict \
  --model-graph skills/npu-memory-modeling/examples/resnet50_graph.json \
  --plan skills/npu-memory-modeling/examples/resnet50_plan.json \
  --out outputs/skill-demo-resnet50

pytest -v tests/
python skills/npu-memory-modeling/scripts/predict_memory.py benchmark-heldout --out outputs/heldout-dense-benchmark
python skills/npu-memory-modeling/scripts/predict_memory.py benchmark-public --out outputs/public-benchmarks
```

## 开源与公开实测验证摘要（零经验常数）

- **12 组独立开源稠密模型 910B2 Held-Out（`Qwen2.5-0.5B/7B`、`Qwen3-0.6B`、`SmolLM2-360M`、`TinyLlama-1.1B`、`Mistral-7B-v0.3`）**：
  - 结构参数量 **6/6** 逐元素一致，整体 **`allocated` MAPE = `1.01%`**（单卡 `1.14%`、4 卡纯 NPU FSDP2 `0.12%`、4 卡 CPU Offload FSDP2 **`1.42%`**，显著优于早期基准的 `6.28%` / `32.04%`）；
  - 快照触发栈命中 **10/12**，阶段计数器命中 **11/12**。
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
