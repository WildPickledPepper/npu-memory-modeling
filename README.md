# NPU / GPU 显存建模（Agent Skill + `mempred` 离线预测包）

本仓库是**零先验 / 零实测标定**的离线 GPU/NPU 训练与推理显存预测系统，同时提供：

1. **标准 Agent Skill 包**：[skills/npu-memory-modeling/SKILL.md](skills/npu-memory-modeling/SKILL.md)（通过 [.agents/skills.json](.agents/skills.json) 注册，支持 Antigravity / 兼容 Agent 按需自动发现与调用）。
2. **独立零外部依赖预测库**：[src/mempred/](src/mempred/__init__.py)（仅需 Python 3.11+ 标准库，不加载模型权重、不执行设备算子）。

核心分解：**`每卡峰值 = 常驻静态底座 (Y1..Y7) + 计算图内/图外运行时事件瞬时动态`**，默认以每卡逻辑 `allocated` 字节为精确对齐口径，分配器 `reserved` 区间另行报告。

## 快速上手（Skill 入口脚本 & CLI）

无需配置 `PYTHONPATH`，在任意工作目录均可直接调用 Skill 封装入口：

```bash
# 1. 离线解析模型配置 / 可选 modeling_*.py AST 源码 / 本地 .safetensors 头文件
python skills/npu-memory-modeling/scripts/predict_memory.py inspect-model \
  --model-config configs/models/deepseek_v3_4l_demo.json

# 2. 计算第一步静态常驻账本（Y1..Y7 与 CPU 卸载占用）
python skills/npu-memory-modeling/scripts/predict_memory.py static \
  --model-config configs/models/deepseek_v3_4l_demo.json \
  --plan skills/npu-memory-modeling/examples/sample_plan.json

# 3. 构图并导出排序算子表、可视化曲线与 SHA-256 封存清单 seal.json
python skills/npu-memory-modeling/scripts/predict_memory.py predict \
  --model-config configs/models/deepseek_v3_4l_demo.json \
  --plan skills/npu-memory-modeling/examples/sample_plan.json \
  --out outputs/skill-demo

# 4. 运行全部单测与 19 组昇腾 910B2 实测对账基准
pytest -v tests/
python skills/npu-memory-modeling/scripts/predict_memory.py benchmark --out outputs/qwen4-benchmark
python skills/npu-memory-modeling/scripts/predict_memory.py benchmark-heldout --out outputs/heldout-dense-benchmark
```

## 跨模型与跨并行实测精度摘要（零实测标定）

- **Qwen4 混合 MoE（7 组 910B2 实测，含 FSDP2 / 细粒度 wrap+prefetch / HSDP 2×2 / EP=4 / CCE+激活卸载 / 梯度累积 / 纯 NPU BF16 AdamW）**：**7/7** 峰值算子命中，**MAPE = `0.99%`**，最大误差 `2.41%`。
- **独立 6 个开源稠密模型 12 组 Held-Out（`Qwen2.5-0.5B/7B`、`Qwen3-0.6B`、`SmolLM2-360M`、`TinyLlama-1.1B`、`Mistral-7B-v0.3`）**：**6/6** 参数量完全一致，**12/12** 快照触发算子命中，总体 **MAPE = `1.12%`**（单卡 `1.13%`、纯 NPU FSDP2 `0.11%`、CPU Offload FSDP2 `2.09%`）。
- **公开快照**：Ascend ResNet50 初始化 `89.96 MiB`（`0.00%`）、全局峰值 `449.66 MiB`（`0.00%`）。

## 仓库导航

| 目录 / 文件 | 职责 |
|---|---|
| [.agents/skills.json](.agents/skills.json) | Antigravity Workspace Skill 清单注册 |
| [skills/npu-memory-modeling/](skills/npu-memory-modeling/SKILL.md) | Agent Skill 主说明、独立 CLI 脚本、`references/` 与 `examples/` |
| [src/mempred/](src/mempred/__init__.py) | 核心预测包：静态账本、AST 源码扫描、`safetensors` 头文件校验、图内/图外 DAG、安全快照回放与封存 |
| [benchmarks/](benchmarks/run_qwen4_benchmark.py) | 7 组 Qwen4 与 12 组 Held-Out 稠密 910B2 对账脚本及脱敏真值 |
| [configs/](configs/README.md) | 开源模型配置与训练并行方案模板 |
| [docs/显存建模.md](docs/显存建模.md) / [docs/前人工作.md](docs/前人工作.md) | 主研究文档与前人工作综述 |
| [docs/mempred_design.md](docs/mempred_design.md) | `mempred` 实现架构与对账详情 |
| [tests/](tests/) | 单元测试、Skill 包契约测试与 910B2 精度门禁 |

项目更新见 [CHANGELOG.md](CHANGELOG.md)，维护约定见 [AGENTS.md](AGENTS.md)。
