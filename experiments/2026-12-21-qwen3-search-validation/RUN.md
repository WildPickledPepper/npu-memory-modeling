# Qwen3-32B 单机 8 卡采样

在已分配的空闲昇腾单机上解压并进入本目录。需要 8 张本地可见卡、已配置的 HCCL 和 CANN、PyTorch 2.10.x、配套 torch_npu、Transformers 4.57.1 和 safetensors。权重目录应包含 config.json 和完整的 BF16 safetensors，分片文件应实际位于该目录下。记录卡型号、物理卡与进程映射、每卡可用显存、CANN 版本和权重版本。

```bash
export WEIGHTS=/path/to/Qwen3-32B
python bench.py --weights "$WEIGHTS" --check-only
python bench.py --weights "$WEIGHTS" --cases A01 A02 --out run-01
```

预检只查配置、权重头、文件长度和词元，不能证明训练能在目标硬件启动。若未设置 `CANN_VERSION`，可用 `--cann` 传入实际版本。每组重新启动 8 个进程，执行 3 步训练，不保存模型。默认生成相同的固定种子合成词元。可通过 `--tokens` 指定连续小端 int64 文件，所有组必须使用同一组输入。每次调用使用新的输出目录。任一配置失败时停止，不自动调整参数。

首轮结束后，确认实测余量再决定后续组。A03 至 A08 逐步减少重计算。A07、A08 和 B01、B02 可能超出设备容量。C01、C02 使用 CPU 卸载，需要另核主机内存、锁页限制和 CPU 优化器支持。各阶段单独启动，勿一次跑完全部组。

```bash
python bench.py --weights "$WEIGHTS" --cases A03 A04 --out run-02
python bench.py --weights "$WEIGHTS" --cases A05 A06 --out run-03
```

保留每个输出目录的 `run.json` 和各组内的 `rank-*.jsonl`、`exit.json`。若中断后残留 `input.private.bin`，请勿传出。只打包 JSON 和 JSONL 记录。不要包含权重、训练数据、主机名或环境变量。
