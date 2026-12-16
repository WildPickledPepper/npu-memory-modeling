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

双副本、FP32、线性层 1024→512 带偏置、批大小 2、无动量 SGD。只统计每个 rank 从进入 `post_backward` 到返回期间，相对于已有参数与梯度，额外存活的张量底层存储。按存储身份去重，弱引用跟踪释放；不统计进程内存、分配器缓存及通信库内部工作区。

| 分支 | 预测及核对一致的额外峰值（B） | CPU 触发动作 |
|---|---:|---|
| h16：权重梯度压缩再解压 | 3,145,728 | `_to_copy` |
| h0：不压缩 | 0 | 无新增分配 |
| mc：合并梯度 | 2,099,200 | `cat` |
| mi：逐张量原地归约 | 0 | 无新增分配 |
| fv：展平后使用视图 | 2,099,200 | `cat` |
| fc：展平后克隆视图 | 4,198,400 | `clone` |

六个预测均在实测前封存。每个预测对应 rank 0、1 各两步，24 次观察全部一致，并非 24 个独立配置。两个 rank 都在 CPU 上，预测采用对称副本的单进程结果。结果不验证整步峰值、其他模型尺寸或真实 GPU/NPU 通信行为。
