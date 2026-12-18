#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."

# 1. Inspect open-source modeling_*.py or training scripts via AST without execution
# python skills/npu-memory-modeling/scripts/predict_memory.py inspect-source --model-source <modeling_xyz.py>

# 2. Static ledger only: a preset is not evidence of the target framework.
python skills/npu-memory-modeling/scripts/predict_memory.py static \
  --model-graph skills/npu-memory-modeling/examples/qwen25_0.5b_graph.json \
  --plan skills/npu-memory-modeling/examples/sample_plan.json

# 3. Inspect a declarative placement overlay.
python skills/npu-memory-modeling/scripts/predict_memory.py static --compact \
  --model-graph skills/npu-memory-modeling/examples/qwen25_0.5b_graph.json \
  --plan skills/npu-memory-modeling/examples/sample_plan.json \
  --runtime-spec skills/npu-memory-modeling/examples/custom_runtime_spec_example.json

# 4. Exercise the reviewed synthetic trainer, not a claim about real model implementations.
examples=skills/npu-memory-modeling/examples
mkdir -p outputs
out=$(mktemp -d outputs/skill-demo.XXXXXXXX)
python skills/npu-memory-modeling/scripts/predict_memory.py extract-facts \
  --evidence-root "$examples" --config demo_train_args.json --source demo_trainer.py --out "$out/facts.json"
for graph in qwen25_0.5b_graph deepseek_mla_moe_4l_graph resnet50_graph; do
  python skills/npu-memory-modeling/scripts/predict_memory.py predict \
    --model-graph "$examples/$graph.json" --plan "$examples/demo_plan.json" \
    --evidence-root "$examples" --facts "$out/facts.json" \
    --framework-spec "$examples/demo_framework.json" --out "$out/$graph"
done
