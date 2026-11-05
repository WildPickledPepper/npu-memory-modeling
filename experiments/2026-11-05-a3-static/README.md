# A3 训练静态显存采样

## 给服务器 agent 的任务

在同一台 Atlas A3 的 **16 个可见逻辑 NPU** 上运行短训练。逐卡核对常驻模型权重、独立主权重、AdamW 状态、梯度缓冲、模型缓冲、框架辅助缓冲和可单列的格式开销。每组先保存预测及其依据，再读取实测。保留各卡的偏差和未知项。

按顺序跑 `qwen8`、`gptoss20`、`qwen30`、`v4flash4`。前三组是今天的优先样本。V4 四层改用随机初始化，属于拟测配置。遇到单组模型适配、算子或显存错误，保留日志和配置后继续其余组。

| 用例 | 模型配置来源 | 主干 FSDP 分片数 | 专家并行数 | 同一专家的分片数 |
|---|---|---:|---:|---:|
| `qwen8` | `Qwen/Qwen3-8B` | 16 | 1 | 1 |
| `gptoss20` | `openai/gpt-oss-20b` | 16 | 4 | 4 |
| `qwen30` | `Qwen/Qwen3-30B-A3B` | 16 | 1 | 1 |
| `v4flash4` | `deepseek-ai/DeepSeek-V4-Flash` | 16 | 1 | 1 |

四组都使用 MindSpeed-LLM FSDP2 后端。张量、流水线和上下文并行度均为 1。用原模型结构随机初始化，模型发布包里的量化设置移除。V4 保留前四层、压缩倍率 `[0, 0, 4, 128]`、原专家数和尺寸，关闭额外的多词元预测层。训练用 AdamW、BF16 计算配置、FP32 梯度归约配置、序列长 1024、每个设备每小批次 1 条、累加 1 次、激活重计算，无卸载。各份常驻张量的精度以实现规则和采样记录核对。

数据由入口固定种子 42 生成 512 条合成英文文本，输出 `train.jsonl`，每行有一个 `text` 字段。MindSpeed 的预训练数据管线按各自 tokenizer 处理成 1024 词元的序列。这组实验验证内存占用，数据和随机权重用于产生可重复的前向、反向及参数更新。

## 在服务器启动

先用 `npu-smi info` 核对可见设备数、单设备可用显存及占用。用服务器已有的兼容 A3 环境，记录 CANN、驱动、TorchNPU、PyTorch、Transformers、FSDPTurbo 版本和实际设备映射。MindSpeed 固定到 `ade52cf3fd027bc998dc43d328d44243d1de5603`。安装与依赖按该版本的 [昇腾安装指南](https://gitcode.com/Ascend/MindSpeed-LLM/blob/ade52cf3fd027bc998dc43d328d44243d1de5603/docs/zh/pytorch/training/install_guide.md) 配置。V4 四层的上游测试用 Transformers **5.8.1**，建议在隔离环境使用该版本。

```bash
git clone https://gitcode.com/iwarma/gpu-memory-modeling.git
cd gpu-memory-modeling
git clone https://gitcode.com/Ascend/MindSpeed-LLM.git outputs/MindSpeed-LLM
git -C outputs/MindSpeed-LLM checkout ade52cf3fd027bc998dc43d328d44243d1de5603

hf download Qwen/Qwen3-8B --local-dir outputs/model-assets/qwen8 \
  --include config.json 'tokenizer*' vocab.json merges.txt 'chat_template*' special_tokens_map.json added_tokens.json

EXP=experiments/2026-11-05-a3-static/run.py
python "$EXP" qwen8 --upstream outputs/MindSpeed-LLM \
  --model outputs/model-assets/qwen8 --out outputs/a3-static/qwen8
```

其他三组用表中的模型 ID 下载同样的文件，再替换用例名和输入、输出目录。可以使用服务器已有的模型目录，脚本只复制配置和 tokenizer。每次启动使用新的输出目录。入口负责生成数据、解析配置和调用上游训练入口，可用 `--prepare-only` 生成配置及数据，检查后再用另一目录正式启动。常规训练共 8 次优化器更新，前 5 步预热，采第 6–8 步。默认关闭 checkpoint 保存。

需要追查通信或框架缓冲时，用相同配置、另一输出目录加 `--profile` 重跑。该模式只开上游内存 profiler，默认采进程 0 和 15。常规采样为定位相位会同步设备，峰值记录应注明这一点。若某组有显著卡间差异，再补采相应进程的 profiler 事件。

## 要采什么

- **每张卡的相位与计数器。** 在前向前、反向后、优化器更新后、梯度清理后采四次。记录全局进程号、本地进程号和逻辑设备号，以及框架已分配、内存池保留、从本步开始的已分配峰值，单位字节。
- **每张卡的分项账本。** `rank-*.jsonl` 记录本地模型参数、梯度、模型缓冲、优化器持有的参数及 AdamW 张量状态。按底层内存块去重。结合引用、实际精度、分片、补齐和设备放置，归入[主文档](../../docs/显存建模.md)的 $Y_{k,1}$ 到 $Y_{k,7}$。例如优化器与模型引用同一块权重时，只在 $Y_{k,1}$ 算一次。
- **生命周期与差额。** 同一地址可能在释放后被复用。四个相位的快照用于定位候选，是否贯穿整个训练步由实现和分配、释放事件确认。框架内部通信桶、预留辅助缓冲及未暴露的格式数据需从源码或内存事件核对。仍未确认的项标为待核实。设备总占用、分配器保留量、动态峰值分别列出。

交接回传每组的 `run.json`、脱敏后的 `resolved.yaml`、逐卡逐项预测与实测表、未归属项以及失败日志摘要。逐卡表至少含进程号、设备号、分项、预测字节、确认字节和证据位置。完整轨迹、原始地址、机器名、绝对路径、权重和原始日志留在服务器 `outputs/`，回传报告只用脱敏信息。未完成的用例注明失败阶段和可复跑的配置。
