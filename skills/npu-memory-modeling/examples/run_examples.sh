#!/usr/bin/env bash
set -euo pipefail

# 1. Inspect open-source modeling_*.py or training scripts via AST without execution
# python skills/npu-memory-modeling/scripts/predict_memory.py inspect-source --model-source <modeling_xyz.py>

# 2. Compute Step-1 static ledger and full DAG prediction for Qwen2.5-0.5B (from HF modeling_qwen2.py)
python skills/npu-memory-modeling/scripts/predict_memory.py static \
  --model-graph skills/npu-memory-modeling/examples/qwen25_0.5b_graph.json \
  --plan skills/npu-memory-modeling/examples/sample_plan.json

python skills/npu-memory-modeling/scripts/predict_memory.py predict \
  --model-graph skills/npu-memory-modeling/examples/qwen25_0.5b_graph.json \
  --plan skills/npu-memory-modeling/examples/sample_plan.json \
  --out outputs/skill-demo-qwen25

# 3. Override framework semantics declaratively via --runtime-spec (partial TP / persistent grad / custom hook)
python skills/npu-memory-modeling/scripts/predict_memory.py predict \
  --model-graph skills/npu-memory-modeling/examples/qwen25_0.5b_graph.json \
  --plan skills/npu-memory-modeling/examples/sample_plan.json \
  --runtime-spec skills/npu-memory-modeling/examples/custom_runtime_spec_example.json \
  --out outputs/skill-demo-custom-runtime

# 4. Predict DeepSeek-style MLA + MoE graph
python skills/npu-memory-modeling/scripts/predict_memory.py predict \
  --model-graph skills/npu-memory-modeling/examples/deepseek_mla_moe_4l_graph.json \
  --plan skills/npu-memory-modeling/examples/sample_plan.json \
  --out outputs/skill-demo-deepseek

# 5. Predict non-Transformer CNN (torchvision ResNet50)
python skills/npu-memory-modeling/scripts/predict_memory.py predict \
  --model-graph skills/npu-memory-modeling/examples/resnet50_graph.json \
  --plan skills/npu-memory-modeling/examples/resnet50_plan.json \
  --out outputs/skill-demo-resnet50

# 6. Run zero-empirical validation suites
python skills/npu-memory-modeling/scripts/predict_memory.py benchmark-heldout --out outputs/heldout-dense-benchmark
python skills/npu-memory-modeling/scripts/predict_memory.py benchmark-public --out outputs/public-benchmarks
