# 共享引擎 `mempred`

[显存峰值预测](../skills/npu-memory-modeling/SKILL.md)和[训练配置寻优](../skills/npu-memory-search/SKILL.md)共用同一套配置推导和显存计算逻辑。[CLI](mempred/cli.py) 负责读取参数，Python 接口从 [mempred](mempred/__init__.py) 导入。

| 任务 | 代码位置 | 职责 |
|---|---|---|
| 解析输入 | [source_inspect.py](mempred/source_inspect.py)、[facts.py](mempred/facts.py)、[safetensors_check.py](mempred/safetensors_check.py) | 静态读取源码、训练配置与权重头，核对输入依据 |
| 表达模型 | [ir.py](mempred/ir.py)、[ops.py](mempred/ops.py)、[config.py](mempred/config.py) | 全局计算图、算子语义和训练计划 |
| 派生配置 | [configuration.py](mempred/configuration.py)、[parallel.py](mempred/parallel.py)、[frameworks/baselines.py](mempred/frameworks/baselines.py) | 按候选选择框架规则、更新图和训练计划，推导各进程的形状与通信 |
| 预测峰值 | [engine.py](mempred/engine.py)、[static_model.py](mempred/static_model.py)、[graph.py](mempred/graph.py) | `run_prediction` 计算指定进程的静态存储、事件生命周期和峰值 |
| 搜索方案 | [search.py](mempred/search.py)、[optimizer.py](mempred/optimizer.py) | `search_configurations` 构建候选并比较跨进程最大峰值。`optimize_configurations` 支持接入自定义预测函数 |
| 交付结果 | [report.py](mempred/report.py)、[visualize.py](mempred/visualize.py)、[search_inputs.py](mempred/search_inputs.py) | 单次预测导出摘要、曲线与封存文件。寻优导出推荐方案的图和计划 |

示例命令见[仓库首页](../README.md)，计算口径与验收见[显存建模](../docs/显存建模.md)。
