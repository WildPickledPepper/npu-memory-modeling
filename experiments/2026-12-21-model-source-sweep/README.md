# 模型源码自动推导全量检查

本次使用 144 组训练前输入，包含 40 个模型名称、50 份模型配置和 34 份 Python 源文件。测试对象是 `inspect-source` 的配置读取、源码扫描与权重形状推导。没有运行训练、读取显存实测或在预测 Skill 中写入验证结果。

## 如何复现

在仓库根目录运行以下命令。第一个参数为训练前材料包根目录，第二个参数为新的输出目录。以下命令复现修复后的结果，修复前的汇总单独保留。使用 Python 3.10 及以上版本，完整数据包保存在本地。

```shell
python -B experiments/2026-12-21-model-source-sweep/run.py outputs/pre-run-inputs-144 outputs/model-source-sweep-recheck
python -B experiments/2026-12-21-model-source-sweep/check.py outputs/pre-run-inputs-144 outputs/model-source-sweep-recheck
```

- `run.py` 校验清单哈希和 1 至 144 的样本编号，对每例索引的所有模型源码逐份调用 CLI。Qwen4 选择嵌套的 `text_config`，其余使用模型配置根节点。MindSpeed 的两份结构配置来自材料包中的启动参数整理。全部 355 次调用成功，重复输入的字段、复核项和候选形状一致。按配置哈希、源码哈希和所选配置段去重，得到 115 对输入。
- `run.py` 另用 AST 统计源码中显式调用 torch.nn.Linear 和 Embedding 的位置，包含分支和嵌套调用。按行号及调用表达式与解析器结果对照。原始 719 处中，排除 84 处通用词表缩放辅助函数、80 处视觉类声明和 10 处多模态外层声明。视觉类中有 34 处可以代入文本配置得到数字，仍然排除。分类规则见 `check.py`。
- `check.py` 直接读取 JSON 中的隐藏维度、头数、专家与投影设置等，用单独编写的形状公式核对已解声明。它不调用推导引擎，不向引擎提供任何模型特例。该核对共用原始配置，并未验证运行时覆盖、实际分支、重复次数、权重共享、偏置、算子工作区或显存峰值。
- 本地输出中，`models.csv` 按模型名称合并，`summary.csv` 区分配置及整组源码，`cases.csv` 和 `files.csv` 保留各次扫描的原始统计。按 `checks.csv` 的 group、status、文件和行号可定位每一处，`reports/` 保留程序原始报告。单份配置可能对应多版源码。Qwen4 的多个实现均参与测试，各声明只说明对应文件的静态表达式，不代表它们同时执行。

## 修复前基线

[逐模型汇总](../../evidence/2026-12-21-model-source-sweep/models.csv)的分母按配置和源码去重。545 处文本候选声明中，363 处能推导权重形状且与复算一致（66.6%），167 处已识别但形状未知，15 处未被候选提取器识别。其余参数类型、框架工厂及间接构造不在分母内。

| 文本候选声明的状态 | 模型名称数 | 训练样本数 |
|---|---:|---:|
| 范围内全部推导 | 12 | 58 |
| 部分推导 | 26 | 75 |
| 没有可统计的声明 | 2 | 11 |

## 修复前的主要缺口

- 模型实现文件可同时包含视觉和文本类。单纯把同一份配置代入所有类会产生不适用的形状，需核对构造函数接收的具体配置。
- Qwen2.5 的 `head_dim` 由 `getattr` 加默认表达式读取。部分 Llama 配置缺少偏置开关，当前程序会连带放弃推导权重形状。构造参数与配置类默认值还需追踪。
- 15 处漏识别涉及 DeepSeek、Kimi 的查询投影条件分支和 Qwen 的条件投影。显式 `nn.Parameter` 声明的 MoE 专家权重超出本次 Linear、Embedding 统计范围。
- MindSpeed 的 GPT 和 GPT-MoE 使用 Megatron 的 `build_module` 等机制创建层，11 组训练输入都能扫描源码，但没有可统计的目标声明。此类情况单列，避免把空集合算作通过。

## 修复后复测

[逐模型复测](../../evidence/2026-12-21-model-source-sweep/models-fixed.csv)和[扩展检查](../../evidence/2026-12-21-model-source-sweep/extra-checks.csv)使用同一批 144 组输入。355 次 CLI 调用均成功，按 JSON、源码和配置段去重为 115 组。增加训练脚本作为配置类选择证据，验证配套配置源码哈希，重复输入仍检查推导结果一致性。扩展后的核对脚本包含按不同调用宽度复算和未启用条件核验。

| 原有 545 处文本声明 | 修复前 | 修复后 |
|---|---:|---:|
| 形状推导并通过公式复算 | 363 | 530 |
| 按源码条件判定未启用并单独复核 | 0 | 15 |
| 识别但形状未知 | 167 | 0 |
| 漏识别 | 15 | 0 |

- 在 38 个含目标声明的模型、133 组训练输入上，530 处按声明计数。同一声明不同调用宽度分别复算，27 处有多组形状。条件候选保留调用条件，实际启用仍需按具体层和调度核查。
- 15 处未启用声明包括按查询低秩配置跳过的 6 处投影，以及位置相关嵌入层列表为空时跳过的 9 处声明。核对脚本从原始配置与配置类默认值单独判断。80 处视觉声明均未再输出文本配置下的候选形状。
- 额外检查 38 处专家门控、上投影及下投影矩阵声明，形状与专家个数、隐藏宽度和专家中间宽度的复算一致。未将其他普通参数或缓冲区计入这项检查。
- 2 个 MindSpeed 模型的 11 组输入单列，复算了 14 处工厂投影的逻辑形状，含自注意力、交叉注意力和分组专家等候选实现。缺少显式设置时，按整除的每头宽度、普通多头分组和启动参数中的 SwiGLU 推断，假设在报告中可查。仅核对矩阵宽度，不代表所有分支都执行或已经推导了每个 rank 的存储。
- 此轮在已知样本上开发并回归，未进行新的独立盲测。测试脚本的公式和统计只用于实验，不进入 Skill 与推导程序。复杂模型的完整计算图、生命周期和峰值准确度需要另验。

## 用实际构造器核对参数

上面的 530 处是源码声明。两套算法用同一份配置复算，可能同时漏掉字段。下面按模型实例中注册的参数名统计，重复训练配置会重复计数。

1. [手工图回归](../../evidence/2026-12-21-model-source-sweep/manual.csv)覆盖 R7、R8 的 137 组。实验脚本校验了封存图的摘要，统一了简写层名。对齐规则参考过历史图，负责展开层数、命名、精度与共享关系。28,436 条参数均与手工图一致，其中 20,043 条形状直接来自候选声明，288 条来自工厂调用，64 条在工厂矩阵上增加专家轴，另有 8,041 条由实验脚本补形状。不能据此声称推导器单独生成了整张图。
2. [构造器对照](../../evidence/2026-12-21-model-source-sweep/meta.csv)使用 PyTorch 2.10.0+cpu，分别加载 Transformers 5.19.0、5.2.0、5.26.0。133 组共 48 份不同的有效配置，逐组校验已安装的模型与配置类文件和材料包中的对应文件，比较前统一换行符。只执行已安装库的构造器和实验包装，不运行训练代码、下载权重或加载远程代码。Kimi 使用 DeepSeek V3 配置类，GLM4.6V 文本模型由实验脚本添加无偏置输出头。按 Python 对象身份检查绑权，未检验不同参数对象底层的存储重叠。
3. 其中 126 组有 R7、R8 手工图，覆盖 37 个模型名称、47 份不同配置。与上一步已对齐的清单比较，27,843 条参数名、形状和对象共享关系全部一致。125 组的精度也一致。[15 项精度差异](../../evidence/2026-12-21-model-source-sweep/meta-differences.csv)均来自 DeepSeek-V4-Flash。手工图和对齐脚本把 `_keep_in_fp32_modules_strict` 命中的参数记为 FP32，训练入口对应的 `from_config(dtype=torch.bfloat16)` 构造结果为 BF16。另用缩小版在 CPU 和 meta 上各构造一次，28 条参数完全一致，都是 BF16。这里只核对初始化完成时的参数。
4. Qwen4 另有 7 组，共用同一份有效配置。精简 JSON 缺少 `hc_lowrank` 等字段，原来复算按默认值 320，原始配置为 256。精简配置下判定的分支状态也不能沿用。合并原始配置和本轮文本、视觉覆盖项，再用自定义文本源码重新推导，每组 972 条文本参数与上游构造器相符，包括形状为 `[256, 8192]` 的输入混合下投影。仅第 54 组有更早的手工图可另核，含视觉共 1,305 条都相符，未验证该早期图的封存摘要。未执行自定义 FSDPTurbo 插件。
5. 11 组 MindSpeed/Megatron 输入只有手工图回归。没有通过本次 Transformers 构造器验证。所有结果均不验证训练时激活、通信寿命、分片和显存峰值。

### 复现参数核对

先执行本页开头的源码扫描。手工图放在本地 `outputs/skill-eval-r[78]/g*/work/<id>/`，需保留原始的 `graph.json` 和 `prediction/seal.json`。使用 Python 3.11，在独立环境安装上述 PyTorch 和匹配的 Transformers。以下三次构造分别在对应版本的环境执行，共用同一个新建的快照目录。也可以用 `--package-dir` 指定包含相应版本及兼容依赖的目录。逐例 JSON 的 `parameters` 字段可直接查看参数名、形状、精度和共享对象。

```shell
python -B experiments/2026-12-21-model-source-sweep/compare_manifests.py outputs/pre-run-inputs-144 outputs/model-source-sweep-recheck outputs outputs/manual-review
# Transformers 5.19.0
python -B experiments/2026-12-21-model-source-sweep/meta_parameters.py outputs/pre-run-inputs-144 outputs/meta-review
# Transformers 5.2.0
python -B experiments/2026-12-21-model-source-sweep/meta_parameters.py outputs/pre-run-inputs-144 outputs/meta-review --package-dir outputs/meta-tf-5.2.0
# Transformers 5.26.0
python -B experiments/2026-12-21-model-source-sweep/meta_parameters.py outputs/pre-run-inputs-144 outputs/meta-review --package-dir outputs/meta-tf-5.26.0
python -B experiments/2026-12-21-model-source-sweep/check_meta.py outputs/pre-run-inputs-144 outputs/manual-review outputs/meta-review outputs/meta-comparison
```

最后一条命令可追加 `--early-graph` 和第 54 组早期手工图路径。省略时该项留空。差异逐项写在 `meta-differences.csv`，不改动封存图。

## 正式入口对照

正式入口已能输出分片前的参数清单。运行下面的命令时，第二个参数指向上文由 PyTorch 生成的快照。最后一个目录必须是新目录。

```shell
python -B experiments/2026-12-21-model-source-sweep/check_inventory.py outputs/pre-run-inputs-144 outputs/meta-review outputs outputs/inventory-review
```

脚本先通过 `inspect-source` 生成 144 组清单，再读取参考数据。[逐例结果](../../evidence/2026-12-21-model-source-sweep/inventory.csv)的两种参考来源有 126 组重叠。没有调用旧实验脚本的补形状逻辑，没有传 `--weight-dtype`。工具从训练脚本构造调用推得 126 组精度，其余 18 组取自配置。

- 对照 133 组 PyTorch meta 快照，34,647 条参数的名称、形状、精度和共享归属均一致。其中 7 组使用完整原始配置叠加训练覆盖项，只比较文本主干和输出头。
- 对照 137 份封存手工图，28,436 条参数的名称、形状和共享归属一致。手工图的 `layer.N` 前缀按原约定统一为 `model.layers.N`。此前需要额外补形状的 8,041 条已由正式入口生成，包含 7,585 条归一化参数、455 条其他结构推导项、1 条训练脚本输出头。DeepSeek-V4-Flash 的 15 处初始化精度采用与 meta 和缩小版 CPU 构造一致的 BF16，历史图保持原样。
- 11 组 MindSpeed 只有手工图参考。此次是已知输入的回归，未验证新模型、分片后本地形状、动态执行图或显存峰值。
