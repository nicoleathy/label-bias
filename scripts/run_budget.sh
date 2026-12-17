#!/bin/bash
# Demonstration-budget sweep (Section 5.4, Table 3, Figure 2).
# 82 tasks with K >= 3, three models, nested k = 4, 8, 16 demonstrations
# (the first k of the main demonstration pool), 4,000-token limit.
# Needs the K >= 3 split written by scripts/run_controlled.sh (make_demo_variants.py).
set -euo pipefail
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
SPLIT=data/eval/superni/coverage_exp/split_k3plus/

MODELS=(
  meta-llama/Llama-3.2-3B-Instruct
  microsoft/Phi-3.5-mini-instruct
  Qwen/Qwen2.5-32B-Instruct
)

for K in 4 8 16; do
  for MODEL in "${MODELS[@]}"; do
    OUT="runs_budget/k$K/$(basename "$MODEL")/${K}_shots"
    [ -f "$OUT/mean_metrics.json" ] && { echo "done: $OUT"; continue; }
    python -m src.superni.run_completions_eval \
      --model "$MODEL" \
      --data_dir "$SPLIT" \
      --task_dir data/eval/superni/classification_tasks/ \
      --num_pos_examples "$K" \
      --max_num_instances_per_eval_task 100 \
      --max_source_length 4000 --max_target_length 47 \
      --eval_bias_score --eval_looc --eval_cc --eval_dc \
      --output_dir "$OUT"
  done
done
