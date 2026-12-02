# 实验记录

目录采用 `YYYY-MM-DD-topic/` 命名。每轮建立 README，记录问题、版本、配置、运行入口、预测封存位置、实测协议、结果和下一步。

从 [实验记录模板](../templates/experiment.md) 开始。预测、实测与对账证据放在 evidence/ 对应目录；原始大文件保存在本地忽略目录。

此前的 [工具辅助对照](2026-11-03-static-reuse/README.md) 保留记录，CPU 观测路线停止沿用。当前先整理静态解析函数，后续使用实际算力上卡验证。

- [2026-12-02-ascend-snapshot-graph-demo/README.md](2026-12-02-ascend-snapshot-graph-demo/README.md)：基于 `Ascend/msinsight` 公开 `torch_npu` 快照的纯离线静态计算图 + 张量存活分析 `allocated` 曲线预测对照实验。
