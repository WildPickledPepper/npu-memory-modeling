# 配置与样例

| 目录 | 用途 |
|---|---|
| [models/](models/) | 模型结构参数，供对应的构图流程读取 |
| [plans/](plans/) | 实验使用的训练计划。复现时按原实验说明选择配套模型与版本 |
| [search/](search/) | 训练配置寻优的候选范围。用通用入口的 `--space` 加载[四卡示例](search/four-card.json)，其中允许 CPU 卸载 |

第一次运行建议使用[快速上手](../README.md#本地快速上手)中的配套输入。[共享模型样例](../skills/npu-memory-modeling/examples/)包含可直接读取的全局计算图、预测计划和 Qwen3 模型尺寸。模型结构 JSON 需要先构图，不能直接作为 `--model-graph` 使用。

实验记录应保留输入的版本与内容哈希。设备登录信息和令牌放在仓库外。
