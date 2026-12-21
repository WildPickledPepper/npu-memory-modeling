# 证据

按 `YYYY-MM-DD-topic/` 保存经过过滤的预测、实测和对账结果，并从 experiments/ 对应记录引用。

标注单位、口径、版本、配置哈希、数据来源和生成时间。仅预测的文件写明尚未实测。原始轨迹、凭证、模型权重和私有运行信息保存在仓库外或已忽略的本地目录。

[2026-11-03-static-reuse/](2026-11-03-static-reuse/) 保存第一轮组件复现的配置、预测、封存哈希、CPU 存储观测和对账结果。统计对象和未覆盖范围在文件内说明；不是 GPU/NPU 实测。

- [2026-12-02-ascend-snapshot-graph-demo/](2026-12-02-ascend-snapshot-graph-demo/) 保存针对 `Ascend/msinsight` 公开 `torch_npu` 快照 `snapshot_1768383987920985470.pkl` 的静态计算图预测与实测 `allocated` 对账结果（`comparison.json`）及阶段对齐曲线对比图（`curve_comparison.html`）。
- [2026-12-18-high-peak-blind/](2026-12-18-high-peak-blind/) 保存 33 例高峰值独立盲测配置（910B2，rank 0 稳态 `allocated` 峰值）的封存预测与实测对账报告（`report.md`）、逐例对照表（`cases.csv`）、分组统计（`summary.json`）及修复后回放对账（`post_review.csv`）。
- [2026-12-18-expanded-blind/](2026-12-18-expanded-blind/) 保存其余 104 例扩大独立盲测配置（覆盖 PyTorch、FSDPTurbo、MindSpeed-LLM + Megatron-LM、DeepSpeed、Accelerate 与 910B2/910B4）的严格核验（90/104）与全量密码学封存（104/104）双重口径对账报告（`report.md`）、逐例对照表（`cases.csv`）、分层统计（`summary.json`）及[修复后回放](2026-12-18-expanded-blind/post_review.csv)。
