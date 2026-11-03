# 显存建模

本次显存建模工作的正式仓库。研究给定模型结构、框架实现、工作负载和并行方案时，如何预测每个 rank 的设备内存占用、峰值及其构成。

当前阶段：**文献调研与建模设计**。尚未建立本轮实现与独立验证结果。

## 从这里开始

1. [研究现状](docs/research-status.md)：已有论文、工具及支持范围。
2. [建模方法与口径](docs/methodology.md)：输入输出、统计口径和验证协议。
3. [研究待办](docs/roadmap.md)：本轮工作顺序及完成标准。

## 目录职责

| 目录 | 内容 |
|---|---|
| [docs/](docs/methodology.md) | 研究总览、建模设计、口径和项目计划 |
| [literature/](literature/README.md) | 每篇论文或每个工具的阅读与复现笔记 |
| [src/](src/README.md) | 本轮正式建模代码，按存储、生命周期、调度等职责组织 |
| [configs/](configs/README.md) | 模型、框架、工作负载和并行配置 |
| [experiments/](experiments/README.md) | 按日期与问题组织的实验记录和重放入口 |
| [evidence/](evidence/README.md) | 过滤后的预测、实测与对账证据 |
| [templates/](templates/experiment.md) | [实验记录模板](templates/experiment.md)与[论文笔记模板](templates/paper-note.md) |

新增代码和实验前，先明确所验证的问题与输出口径。目录中的说明文件用于确定职责，尚不代表实现已经存在。

## 记录约定

- 论文报告、本轮实测和推断分别标注。
- 数字包含单位、测量接口、设备、软件版本和配置。
- `allocated`、`reserved`、进程和整卡占用分别报告；不同时间的峰值不直接相加。
- 预测先封存再验证；使用标定的方法明确记录标定集与独立验证集。
- 未建模的 workspace、通信和运行时项注明未知及影响范围。
- 实现和结论通过本仓库的配置与独立实验建立证据。

项目更新见 [CHANGELOG.md](CHANGELOG.md)，日常维护约定见 [AGENTS.md](AGENTS.md)。
