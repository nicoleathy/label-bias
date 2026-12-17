#!/bin/bash
# Main experiments (Tables 1, 2 and 6): ten models, 279 tasks, k = 8.
# Run from the repository root. Set HF_TOKEN in your environment for gated models.
set -euo pipefail
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python

MODELS=(
  meta-llama/Llama-3.2-3B
  meta-llama/Llama-3.2-3B-Instruct
  microsoft/Phi-3.5-mini-instruct
  microsoft/Phi-3.5-MoE-instruct
  mistralai/Mixtral-8x7B-v0.1
  mistralai/Mixtral-8x7B-Instruct-v0.1
  Qwen/Qwen2.5-32B
  Qwen/Qwen2.5-32B-Instruct
  deepseek-ai/DeepSeek-R1-Distill-Llama-8B
  deepseek-ai/DeepSeek-R1-Distill-Qwen-32B
)

for MODEL in "${MODELS[@]}"; do
  OUT="runs/$(basename "$MODEL")/8_shots"
  [ -f "$OUT/mean_metrics.json" ] && { echo "done: $OUT"; continue; }
  python -m src.superni.run_completions_eval \
    --model "$MODEL" \
    --data_dir data/eval/superni/splits/classification_tasks/ \
    --task_dir data/eval/superni/classification_tasks/ \
    --num_pos_examples 8 \
    --max_num_instances_per_eval_task 100 \
    --max_source_length 2000 --max_target_length 47 \
    --eval_bias_score --eval_looc --eval_cc --eval_dc \
    --output_dir "$OUT"
done
