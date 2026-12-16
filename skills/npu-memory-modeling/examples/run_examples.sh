#!/usr/bin/env bash
set -euo pipefail

# 1. Inspect an open-source DeepSeek-V3 MLA + MoE config offline
python skills/npu-memory-modeling/scripts/predict_memory.py inspect-model \
  --model-config configs/models/deepseek_v3_4l_demo.json

# 2. Compute Step-1 static resident ledger (Y1..Y7 + CPU)
python skills/npu-memory-modeling/scripts/predict_memory.py static \
  --model-config configs/models/deepseek_v3_4l_demo.json \
  --plan skills/npu-memory-modeling/examples/sample_plan.json

# 3. Generate full graph/off-graph prediction, sorted operator table, HTML curve & seal.json
python skills/npu-memory-modeling/scripts/predict_memory.py predict \
  --model-config configs/models/deepseek_v3_4l_demo.json \
  --plan skills/npu-memory-modeling/examples/sample_plan.json \
  --out outputs/skill-demo-deepseek

# 4. Run full 19-case Ascend 910B2 validation suites
python skills/npu-memory-modeling/scripts/predict_memory.py benchmark --out outputs/qwen4-benchmark
python skills/npu-memory-modeling/scripts/predict_memory.py benchmark-heldout --out outputs/heldout-dense-benchmark
