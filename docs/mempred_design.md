# `mempred` v2 显存预测框架设计文档

## 1. 设计哲学：模型侧源码驱动 + 框架侧版本固化

`mempred` v2 严格把**易变的模型架构**与**按版本固定的开源训练框架**彻底分离：

1. **模型侧不写死在工具里**（[ir.py](../src/mempred/ir.py)、[ops.py](../src/mempred/ops.py)、[source_inspect.py](../src/mempred/source_inspect.py)、[safetensors_check.py](../src/mempred/safetensors_check.py)）：
   - Agent 离线读取目标开源模型的 `config.json`、`modeling_*.py`（通过 `inspect_modeling_source()` 纯 AST 提取模块定义、显式 `.float()` 转换与隐式覆写，不执行任何代码）及 `.safetensors` 头文件（`extract_manifest_from_safetensors()` / `verify_manifest_against_safetensors()`）；
   - 照着源码逐行构造模型无关的 `ModelGraphSpec`（JSON 支持 `dims` 符号表达式、`repeat` 与 `first_replace` 折叠，Python 侧提供 `ModelGraphBuilder`）。
   - 内置 25 个遵循 PyTorch ATen / `derivatives.yaml` 语义的前反向算子原语（`embedding`、`linear`、`matmul`/`bmm`、`conv1d`/`conv2d`、`batch_norm2d`、`max_pool2d`、`adaptive_avg_pool2d`、`view`/`reshape`/`flatten`/`transpose`/`permute`/`slice`、`contiguous`/`repeat_kv`/`cat`、`rmsnorm`、`layer_norm`、`relu`/`silu`/`gelu`/`silu_mul`、`add`、`cast`、`softmax`、`flash_attention`、`cross_entropy`、`chunked_cross_entropy`、`square_mean_loss`、`grouped_matmul`、`ep_all_to_all`），以及支持任意自定义算子前后向缓冲声明的 `custom_op`。
2. **框架侧兼具“版本预设”与“可组合声明式 `RuntimeSpec`”**（[runtime_spec.py](../src/mempred/runtime_spec.py)、[frameworks/](../src/mempred/frameworks/__init__.py)、[config.py](../src/mempred/config.py)）：
   - 常用框架（`pytorch_2.10_fsdp2`、`pytorch_2.x_single`、`pytorch_2.x_ddp`、`deepspeed_zero1/2/3`）本质上就是预存的 `RuntimeSpec` 配置，并在 `prediction_summary.json` 中记录对应源码依据；
   - 遇到**任何未知框架、新版本或定制脚本**（如 PyTorch FSDP1、HF Accelerate、Megatron/MindSpeed 分布式优化器、仅切分 FFN 的局部 TP、自定义通信桶/Hook），Agent 可直接通过 `framework_profile: "custom[:name]"` + `RuntimeSpec` JSON（`ShardingRule`、`ResidentBufferSpec`、`CustomRuntimeHook`、`persistent_grad_buffer`、`separate_param_grad_copy`、`optimizer_temp_mode`）现场拼装，无需修改工具源码；
   - 支持统一 `FSDP2` / `HSDP`（纯 NPU 与 CPU Offload 均在 `final_callback` 前保留 FP32 RS 分片）、`reshard_after_forward=False` 通信缓冲释放、流水线 `1f1b` 与 `fill_drain` 通用跨 stage 张量注入、`zero_grad(set_to_none=False)` 持久化梯度桶以及 `CustomRuntimeHook` 生命周期执行器。
3. **零经验常数与零拟合原则**：
   - 不使用 `reserved` 经验倍率（仅输出物理下界 `reserved_lower_bound >= steady_peak_bytes` 并把碎片标为 `unknown`）；
   - `base_runtime_bytes`、`init_workspace_bytes`、`op_workspace_bytes` 默认全部为 `0`，未知或缺源码部分显式汇总到 `unknown_items`。

## 2. 账本、守恒扫描与封存输出

- **第一步静态账本**（[static_model.py](../src/mempred/static_model.py)）：按显式 `ModelManifest` 计算 $Y_1 \sim Y_7$ 与 `cpu_resident_bytes`，支持去重 `tied_to`、TP/EP 维度切分、dim-0 FSDP2 分片与补齐、量化分组元数据、模型无关的 2D 权重 `LoRA` 适配器自动生成及 `head_only` 冻结。
- **第二步生命周期扫描与封存**（[graph.py](../src/mempred/graph.py)、[engine.py](../src/mempred/engine.py)、[report.py](../src/mempred/report.py)、[visualize.py](../src/mempred/visualize.py)）：
  - `MemoryGraph.sweep()` 校验步末 `after_bytes == resident_steady_bytes` 与峰值处 `reconciled_live_bytes == peak_bytes`；
  - 输出 `prediction_summary.json`（`mempred-v2`）、按 `event_id` 排序的 `event_table.csv`/`event_table.md`、`curve_report.html` 以及覆盖所有 `src/mempred/**/*.py` 与产物的 `seal.json`（`mempred-seal-v2`）。

## 3. CLI 用法

```bash
python skills/npu-memory-modeling/scripts/predict_memory.py inspect-source --model-source <modeling_*.py> [--train-script <train.py>]
python skills/npu-memory-modeling/scripts/predict_memory.py extract-safetensors --weights-dir <dir> [--out manifest.json]
python skills/npu-memory-modeling/scripts/predict_memory.py verify-manifest --model-graph <graph.json> --weights-dir <dir>
python skills/npu-memory-modeling/scripts/predict_memory.py static --model-graph <graph.json> --plan <plan.json> [--runtime-spec <spec.json>]
python skills/npu-memory-modeling/scripts/predict_memory.py predict --model-graph <graph.json> --plan <plan.json> [--runtime-spec <spec.json>] --out <out_dir>
python skills/npu-memory-modeling/scripts/predict_memory.py replay-snapshot <snapshot.pickle>
python skills/npu-memory-modeling/scripts/predict_memory.py benchmark-heldout --out outputs/heldout-dense-benchmark
python skills/npu-memory-modeling/scripts/predict_memory.py benchmark-public --out outputs/public-benchmarks
```
