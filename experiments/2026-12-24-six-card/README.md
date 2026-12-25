# 六卡 FSDP2 实机采样

2026-12-24 在一台 8 卡 Ascend 910B4 主机上使用 6 卡联合训练。进程 0、1、2、3、4、5 依次对应物理卡 0、1、2、3、6、7，按 HCCL 初始化日志核实。仅向独立容器映射这六张卡。使用本地镜像，宿主机 Python 环境未修改。Python 3.12.16、PyTorch 2.10.0+cpu、torch_npu 2.10.0.post7、Transformers 5.19.0、CANN 9.2.1，驱动工具 npu-smi 26.1.1。

模型为 Qwen3-0.6B，加载本地预训练权重，绑定输入嵌入和输出头，共 596049920 个参数。单文件 model.safetensors 的 SHA-256 为 `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`。输入为固定种子的合成词元。全量 BF16 训练，FP32 归约，eager 注意力，外置 FP32 交叉熵，AdamW foreach，学习率 1e-5。每层、末尾归一化及根模块各调用一次 `fully_shard`，一维六卡网格。

## 配置和口径

[采样脚本](sample.py)的 `CASES` 定义 9 组。A01–A03 固定序列长度 512，微批量为 1、2、4。A04 和 A05 序列长度 2048，微批量为 1、2。A06 序列长度 4096，微批量为 1。相对 A01，A07 关闭重计算，A08 关闭前向后重分片，A09 将梯度累积改为两次。全局批量等于六倍微批量乘累积次数，随配置改变。不同全局批量的结果不直接用于比较同一工作负载下的搜索排名。

每组重启 6 个进程，重新加载权重，执行 3 个训练步，每步分别同步并记录前向、反向、优化器和清梯度阶段。第 3 步额外采集每卡分配器快照。未将权重加载、模型初始化计入步内 allocated 峰值，reserved 可包含早期遗留的缓存。阶段同步和快照采集会影响时序，耗时不用于吞吐量比较。

[逐步数据](../../evidence/2026-12-24-six-card/steps.csv)含 162 行。每次累积的前反向取各自最大值。[汇总](../../evidence/2026-12-24-six-card/summary.csv)按第 3 步各卡 `max_memory_allocated` 最大值选 rank，并列时取最小编号。`max_reserved_B` 和 `max_replay_B` 独立取最大值。未采进程总体或整卡峰值。54 份快照按 `free_requested` 回放，起止占用与采样记录一致。回放峰值与计数器峰值存在差异，最大约 113.22 MiB，出现于 A07，原因未核实。结果属于新增实测，未事先封存预测，不计入独立盲测精度。

## 复现

确认所选设备空闲且顺序与 `--devices` 一致。该参数只记录映射，设备隔离由容器完成。先用六个进程分别对数值 1 至 6 做 HCCL AllReduce，确认结果均为 21。每组使用新目录，命令成功退出后写入完成标记。

```bash
set -eu
export HCCL_CONNECT_TIMEOUT=180 HCCL_EXEC_TIMEOUT=60
export HCCL_ALGO=level0:ring HCCL_OP_EXPANSION_MODE=HOST
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
for job in A01 A02 A03 A04 A05 A06 A07 A08 A09; do
    test ! -e "$OUT/$job"
    torchrun --standalone --nproc_per_node=6 sample.py "$job" --weights "$WEIGHTS" \
        --out "$OUT" --devices 0,1,2,3,6,7 --snapshot
    echo done > "$OUT/$job/success"
done
```

首次 A01 的默认通信路径反向 ReduceScatter 超时，调整为上述设置后重新执行。首次 A09 在设备 1 初始化时超时，使用相同设置另起目录重试成功。两次失败未计入结果。原始文件仅在本地忽略目录和采样主机留存。回传后逐文件核对 SHA-256。在仓库根目录使用下列命令生成新报告。

```bash
python -B experiments/2026-12-24-six-card/verify.py outputs/sampling/2026-12-24/six-card outputs/six-card-replay
```

## 扩大模型范围

第二批使用[扩展采样入口](expand.py)。B01–B03 使用 Qwen3-8B 全部 36 层，微批量与长度依次为 1×512、2×512、1×2048。C01–C03 使用 Qwen3.5-2B 的 24 层文本模型，依次为 1×512、2×512、1×1024，未运行视觉塔。日志确认线性注意力使用 PyTorch 参考实现。预训练模型先在 CPU 上加载，再逐层移到 NPU 并分片。B 组单独包装嵌入与输出头，C 组绑定的权重归根模块。6 组均开启重计算、前向后重分片，累积 1 步。见[逐步记录](../../evidence/2026-12-24-six-card/extended/steps.csv)和[汇总](../../evidence/2026-12-24-six-card/extended/summary.csv)。

沿用上述环境，启动时把 `sample.py` 换成 `expand.py`，并按组指定对应权重。使用 `verify.py --expanded --cases B01 B02 B03 C01 C02 C03` 可单独核对这一批，两个位置参数仍为原始记录目录和新输出目录。

D01 和 D02 使用 DeepSeek-V2-Lite，27 层、15706484224 个参数，采用 eager 逐专家计算。微批量 1，序列长度分别为 128、256。两组第 3 步最高 allocated 均出现在 rank 3、物理卡 3 的反向阶段。12 份快照均已回放。见[逐步记录](../../evidence/2026-12-24-six-card/deepseek/steps.csv)和[汇总](../../evidence/2026-12-24-six-card/deepseek/summary.csv)。使用 `verify.py --expanded --cases D01 D02` 单独核验。该组未纳入 A、B、C 三组 Agent 复核。

## 六卡 Skill 验证

从训练环境取得源码与模型配置，冻结训练入口、输入、引擎与 Skill。各 Agent 仅获得训练前材料，按组审查并封存 rank 0。主线程此前已检查实测，属于事后回归。每例先核对封存、修订、实际候选和冷启、稳态峰值，再用相同图与计划对另外 5 个进程重新模拟，不沿用 rank 0 的审阅回执。分别对比第 3 步同一进程、同一物理卡的快照回放和训练计数器。见[核验脚本](check_skill.py)。

```bash
python -B experiments/2026-12-24-six-card/check_skill.py outputs/six-skill-r1 evidence/2026-12-24-six-card C outputs/check-C.csv
```

分别用 A、B、C 复算并输出到同一新目录的 `A.csv`、`B.csv`、`C.csv`。使用 `python -B experiments/2026-12-24-six-card/summarize_skill.py 复算目录 outputs/sampling/2026-12-24 新汇总文件.csv` 核对峰值事件和并列进程，见[逐例汇总](../../evidence/2026-12-24-six-card/review/summary.csv)。输入锁摘要为 `602c5a330afd9f8ac3dd9be887657105746a886fd8a56ce77a3d912fefdb4af8`。三个 Agent 均报告写权限重试，C 组另在指定输出目录外做了权限诊断。未报告接触实测，隔离靠任务约束。

| 模型 | rank 0 正式例数 | 对快照平均绝对百分比误差 | 对计数器平均绝对百分比误差 |
| --- | ---: | ---: | ---: |
| [Qwen3-0.6B](../../evidence/2026-12-24-six-card/review/A.csv) | 9 | 5.32% | 5.77% |
| [Qwen3-8B](../../evidence/2026-12-24-six-card/review/B.csv) | 3 | 0.36% | 0.51% |
| [Qwen3.5-2B 文本](../../evidence/2026-12-24-six-card/review/C.csv) | 3 | 13.47% | 13.47% |
| 总计 | 15 | 5.96% | 6.26% |

15 例 rank 0 均为有未决项的正式预测，封存复算一致。对快照全部低估，中位绝对百分比误差 2.04%，平均绝对误差 0.292 GiB。A01、A07、A09、C01–C03 超过 5%。A01、A09 六卡均在 `add_Tensor` 出现 296.75 MiB 短时分配。A07、A08 实测峰值在 `matmul_backward`，均有 446.13 MiB 短时分配，预测峰值在 `log_softmax.backward`。这些块在下一条事件同址等大请求释放。不同触发点的峰值差不能直接归因于单笔分配。

加入 75 条非正式逐卡复算后，90 个点对快照平均绝对百分比误差 5.95%，对计数器 6.24%。参数量全部匹配。15 例的快照均为 rank 0–4 并列最高。预测有 8 例完全匹配最高进程集合，A02–A08 预测六卡并列，未区分 rank 5。该轮无法验证最高峰只出现在非零 rank 时的识别能力。另两例 DeepSeek 未参加本次验证。

[C 组结果](../../evidence/2026-12-24-six-card/review/C.csv)中，3 例正式预测的参数量均与实机相同，均保留未决项。rank 0 对快照平均绝对百分比误差为 13.47%。预测触发点为绑定权重梯度相加，18 份快照峰值都发生在 `add_Tensor` 调用中的 1017120768 B 分配，紧接着同址请求释放。按反向顺序和张量尺寸推断为共享权重梯度相加期间的额外临时存储。底层具体用途未确认，未回填预测公式。C 组 rank 5 的预测与实测峰值均略低于 rank 0。

## FSDP2 非均匀分片回归

固定 A、B、C 的已审图、训练设置和各进程设备映射，用新版本引擎重新模拟。原预测和审阅回执保持不变。见[回归脚本](check_shards.py)和[逐卡记录](../../evidence/2026-12-24-six-card/shards.csv)。复现需本地冻结输入、原预测包和原始快照。

```bash
python -B experiments/2026-12-24-six-card/check_shards.py outputs/six-skill-r1 outputs/sampling/2026-12-24 evidence/2026-12-24-six-card outputs/shard-replay.csv
```

按训练时 PyTorch 2.10 源码核对存储。`_fsdp_param.py` 第 380–404 行为补齐权重创建本地视图，`adam.py` 第 178–187 行按参数视图创建动量。`_fsdp_collectives.py` 第 516–540 行先逐参数补齐再计算归约缓冲区，第 602–616 行先对整块输出转型再建立有效梯度视图。以上规则按分片组和每个参数的形状推导。

第 3 步，15 例的最高进程集合均为 rank 0–4 并列，回归前 8 例一致，回归后 15 例一致。每例先算 rank 0 与 rank 5 各自步内峰值之差，再比较预测和快照的差距。该指标的平均绝对误差从 3.894 MiB 降至 1.968 MiB，仅衡量卡间差异。90 个逐卡点的峰值平均绝对百分比误差从 5.946% 变为 5.949%，本次没有降低整体峰值误差。

快照末态 90 个点的活跃块请求总量均比模型稳态常驻量多 1 B。权重、两个动量和模型缓冲区的请求大小及数量与末态分布相符，每个点另有一笔 1 B 请求，其来源未核实。实际分配块大小还会受到分配器的影响。以 A02 为例，rank 0 和 5 的末态请求差为 1.978 MiB，模型给出同样结果，实际分配差为 4.853 MiB。未将该额外差额写入分片规则。该回归未覆盖 DeepSeek 的逐卡预测。

## 跨框架逐卡回归

从已有四卡采样选择 20 组，覆盖 FSDP1、FSDP2、HSDP、ZeRO-1/2/3、FSDPTurbo、TP、PP、CP、SP 和 EP。使用原始训练前配置、当前自动建图和模拟引擎，核对进程 0–3 与物理卡 4–7 的映射。按各进程第 3 步逻辑已分配字节与同卡快照比对，保留精确并列关系。此处是事后诊断，不替换历史封存，也未采集新设备数据。

运行 `python -B experiments/2026-12-24-six-card/check_parallel.py outputs/parallel-replay.csv`。需本地 R15 输入和四卡快照。见[脚本](check_parallel.py)、[原采样版本和配置](../../evidence/2026-12-16-sampling/captures.csv)及[逐卡数据](../../evidence/2026-12-24-six-card/parallel.csv)。

80 个逐卡点平均绝对百分比误差 1.275%。20 组中有 16 组最高进程集合完全一致，其中 15 组实测四卡并列。5 组只有一个进程最高，预测仅在第 94 例流水线正确识别了 rank 3。第 89、95、142、144 例仍预测四卡并列，实测最高进程分别为 0、1、2、0。第 95 例的 rank 1 在矩阵乘法反向达到峰值，其余三个进程在优化器阶段达到峰值。未用这些差额反推分流比例。非均匀 TP、CP 和给定 EP 分流矩阵的合成验证见[布局测试](../../tests/test_rank_layouts.py)和[并行测试](../../tests/test_parallel_prediction.py)。
