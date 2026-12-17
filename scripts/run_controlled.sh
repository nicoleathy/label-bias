#!/bin/bash
# Controlled label-coverage experiment (Section 5.3, Figure 1).
# 82 tasks with K >= 3, four models, k = 8. Demonstrations are redrawn so that
# they contain every label (drop0), all but one label (drop1), or a random
# sample (random), with two draws (s0, s1) for drop0 and drop1.
# Run from the repository root after scripts/prepare_superni_data.sh.
set -euo pipefail
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
VARIANTS=data/eval/superni/coverage_exp

python scripts/make_demo_variants.py \
  --task_dir data/eval/superni/classification_tasks \
  --split_file data/eval/superni/splits/classification_tasks/test_tasks.txt \
  --out_root "$VARIANTS" --k 8 --min_k 3 --seeds 0 1 --drops 0 1

MODELS=(
  meta-llama/Llama-3.2-3B-Instruct
  microsoft/Phi-3.5-mini-instruct
  Qwen/Qwen2.5-32B-Instruct
  mistralai/Mixtral-8x7B-Instruct-v0.1
)
CONDITIONS=(drop0_s0 drop1_s0 random_s0 drop0_s1 drop1_s1)

for COND in "${CONDITIONS[@]}"; do
  for MODEL in "${MODELS[@]}"; do
    OUT="runs_coverage/$COND/$(basename "$MODEL")/8_shots"
    [ -f "$OUT/mean_metrics.json" ] && { echo "done: $OUT"; continue; }
    python -m src.superni.run_completions_eval \
      --model "$MODEL" \
      --data_dir "$VARIANTS/split_k3plus/" \
      --task_dir "$VARIANTS/$COND/" \
      --num_pos_examples 8 --pos_examples_set_i 0 \
      --max_num_instances_per_eval_task 100 \
      --max_source_length 2000 --max_target_length 47 \
      --eval_bias_score --eval_looc --eval_cc --eval_dc \
      --output_dir "$OUT"
  done
done
