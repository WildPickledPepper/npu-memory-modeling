# 框架组件盲测：梯度后处理

目标是检验未内置的框架组件能否由 Agent 独立阅读后写成事件程序。选用真实组件和自定义训练入口，不等同于运行这三套框架的完整训练器。

## 复现

1. 在忽略的工作目录准备以下三个公开版本的原始文件，保存为括号中的文件名。`measure.py` 校验原始字节的 SHA-256，仅加载指定的类和函数。不要对下载内容转换换行符。
   - [Horovod v0.28.1](https://raw.githubusercontent.com/horovod/horovod/v0.28.1/horovod/torch/compression.py)（`horovod.py`）
   - [MMCV v1.7.2](https://raw.githubusercontent.com/open-mmlab/mmcv/v1.7.2/mmcv/runner/dist_utils.py)（`mmcv.py`）
   - [FairScale v0.4.13](https://raw.githubusercontent.com/facebookresearch/fairscale/v0.4.13/fairscale/nn/misc/flatten_params_wrapper.py)（`fairscale.py`）
2. 将 [train.py](train.py) 一并作为输入。复测时只提供这四份输入和 [Skill](../../skills/npu-memory-modeling/SKILL.md) 的工作流、事件契约、示例与 CLI，不提供本页、验证矩阵、旧预测和实测。让独立 Agent 写同一张图、同一份计划和六个事件程序。各自执行 `check-framework`、`predict`，每个预测包存到 `<pred>/<case>/`。先运行 `python verify.py --pred <pred>` 校验封存，再测量。
3. 独立环境使用 Python 3.11、PyTorch 2.7.1+cpu、Gloo 两进程。在本目录运行 `python measure.py --sources <inputs> --out <measured>`，再运行 `python verify.py --pred <pred> --measured <measured>`。脚本检查字节数，触发动作另按算子语义核对。两个输出目录均应在忽略的本地目录下。

## 观察口径与结果

双副本、FP32、线性层 1024→512 带偏置、批大小 2、无动量 SGD。按存储身份去重，弱引用跟踪释放；统计常驻参数与算子返回时可见的张量存储，不统计进程内存、分配器缓存、算子内部临时量及通信库内部工作区。

### 整步峰值（使用原封存预测补测）

从输入生成到 `zero_grad`，覆盖前向、损失、反向、梯度后处理和优化器。首步与第二步分别读取原预测的 `cold_peak` 和 `steady_peak`。PyTorch 2.7.1+cpu、Gloo，两个 CPU 进程（rank 0 和 1）各两步；每个配置的四次观察一致。下表单位为每进程字节。

| 分支 | 封存预测 | 整步观测 | 有符号误差 | 观测峰值位置 |
|---|---:|---:|---:|---|
| h16 | 7,344,128 | 7,352,320 | −0.11142% | 解压 `_to_copy` |
| h0 | 4,210,688 | 4,210,696 | −0.00019% | 线性层反向 `sum` |
| mc | 6,297,600 | 6,305,792 | −0.12991% | 合并 `cat` |
| mi | 4,210,688 | 4,210,696 | −0.00019% | 线性层反向 `sum` |
| fv | 6,297,600 | 6,305,792 | −0.12991% | 展平 `cat` |
| fc | 8,396,800 | 8,404,992 | −0.09747% | 克隆 `clone` |

整步平均绝对百分比误差 0.07818%，字节完全相等 0/24。24/24 次预测的峰值环节与观测相同，不代表底层算子逐一命中。后处理达到峰值的四组仍持有输入 `x`（2×1024×4 B），原图未固定其步内存活。在其余两组，实测多出损失和反向种子各 4 B；预测把偏置归约和权重梯度合并为 `proj.linear.backward`。未修改原图或预测器。

### 局部增量

仅比较 `post_backward` 函数内部相对于入口额外存活的张量底层存储。入口已存在的输入不改变这一增量。

| 分支 | 预测及核对一致的额外峰值（B） | CPU 触发动作 |
|---|---:|---|
| h16：权重梯度压缩再解压 | 3,145,728 | `_to_copy` |
| h0：不压缩 | 0 | 无新增分配 |
| mc：合并梯度 | 2,099,200 | `cat` |
| mi：逐张量原地归约 | 0 | 无新增分配 |
| fv：展平后使用视图 | 2,099,200 | `cat` |
| fc：展平后克隆视图 | 4,198,400 | `clone` |

六个预测均在实测前封存。局部增量 24 次观察全部一致，并非 24 个独立配置。预测采用对称副本的单进程结果。两种口径都不验证其他模型尺寸或真实 GPU/NPU 显存峰值。
