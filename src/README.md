# 正式建模代码 (`src/mempred/`)

本目录实现模型无关、零经验常数的 `mempred` v2 离线预测引擎：

- [schema.py](mempred/schema.py) / [config.py](mempred/config.py)：`ModelManifest`、纯框架侧 `TrainingPlan`、`StaticLedger` 与 `PredictionResult` 契约；
- [ir.py](mempred/ir.py) / [ops.py](mempred/ops.py)：模型无关计算图 IR（支持 `repeat` 展开与符号维度）、`ModelGraphBuilder` 与 PyTorch ATen 前反向原语库（含 `custom_op`）；
- [frameworks/](mempred/frameworks/__init__.py)：按开源框架与版本固化的确定性运行时（`pytorch_2.10_fsdp2`、`pytorch_2.x_single`、`pytorch_2.x_ddp`、`deepspeed_zero1/2/3`）；
- [static_model.py](mempred/static_model.py) / [engine.py](mempred/engine.py) / [graph.py](mempred/graph.py)：Step-1 静态 7 项账本、Step-2 inclusive-lifetime 守恒扫描与峰谷提取；
- [source_inspect.py](mempred/source_inspect.py) / [safetensors_check.py](mempred/safetensors_check.py) / [snapshot_replay.py](mempred/snapshot_replay.py)：纯 AST 静态事实提取、`.safetensors` 头文件解析与白名单安全快照回放；
- [report.py](mempred/report.py) / [visualize.py](mempred/visualize.py) / [cli.py](mempred/cli.py)：结构化导出、HTML/SVG 曲线、SHA-256 封存（`seal.json`）与命令行入口。
