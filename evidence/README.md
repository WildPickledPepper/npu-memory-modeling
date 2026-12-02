# 证据

按 `YYYY-MM-DD-topic/` 保存经过过滤的预测、实测和对账结果，并从 experiments/ 对应记录引用。

标注单位、口径、版本、配置哈希、数据来源和生成时间。仅预测的文件写明尚未实测。原始轨迹、凭证、模型权重和私有运行信息保存在仓库外或已忽略的本地目录。

[2026-11-03-static-reuse/](2026-11-03-static-reuse/) 保存第一轮组件复现的配置、预测、封存哈希、CPU 存储观测和对账结果。统计对象和未覆盖范围在文件内说明；不是 GPU/NPU 实测。

- [2026-12-02-ascend-snapshot-graph-demo/](2026-12-02-ascend-snapshot-graph-demo/) 保存针对 `Ascend/msinsight` 公开 `torch_npu` 快照 `snapshot_1768383987920985470.pkl` 的静态计算图预测与实测 `allocated` 对账结果（`comparison.json`）及阶段对齐曲线对比图（`curve_comparison.html`）。
