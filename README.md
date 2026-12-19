# When Does Calibration Work for LLMs? Understanding Label Bias in Large Language Models

Code for the paper *When Does Calibration Work for LLMs? Understanding Label
Bias in Large Language Models* (anonymous submission).

We compare four inference-time calibration methods for LLM classifiers on 279
Super-NaturalInstructions tasks with ten LLMs:

| Method | Prior estimated from |
|---|---|
| Contextual Calibration (CC) | three content-free inputs (`N/A`, empty string, `[MASK]`) |
| Domain Contextual Calibration (DCC) | 20 random-word inputs from the task |
| Leave-One-Out Calibration (LOOC) | held-out demonstrations, averaged within each demonstrated label, then across labels |
| Batch Calibration (BC) | the unlabelled test inputs |

Every method divides each test prediction by its estimated prior.

## Setup

```bash
pip install -r requirements.txt
bash scripts/prepare_superni_data.sh   # downloads Super-NI and builds the 279-task split
```

Gated models (e.g. Llama) need a Hugging Face token in the `HF_TOKEN`
environment variable. All commands are run from the repository root.

## Running the experiments

Each run writes, per model, `full_outputs.pickle` (test predictions),
`cc/`, `dc/`, `looc/` and `bias_score/` sub-directories (the inputs used to
estimate each prior and the BiasScore split), `prompts_info.pickle`
(demonstration labels per task), `task_metrics.csv` and `mean_metrics.json`.

| Script | Paper | What it runs |
|---|---|---|
| `scripts/run_main.sh` | Tables 1, 2, 6 | 10 models, 279 tasks, k = 8 |
| `scripts/run_controlled.sh` | Section 5.3, Figure 1 | 4 models, 82 tasks with K ≥ 3; demonstrations with every label, all but one, or random; two draws |
| `scripts/run_budget.sh` | Section 5.4, Table 3, Figure 2 | 3 models, 82 tasks with K ≥ 3, nested k = 4, 8, 16 |

A single run:

```bash
python -m src.superni.run_completions_eval \
  --model Qwen/Qwen2.5-32B-Instruct \
  --data_dir data/eval/superni/splits/classification_tasks/ \
  --task_dir data/eval/superni/classification_tasks/ \
  --num_pos_examples 8 --max_num_instances_per_eval_task 100 \
  --max_source_length 2000 --max_target_length 47 \
  --eval_bias_score --eval_looc --eval_cc --eval_dc \
  --output_dir runs/Qwen2.5-32B-Instruct/8_shots
```

Models are loaded in bfloat16 with `device_map="auto"`; the 32B and
Mixtral models need about 80–100 GB of GPU memory. Candidates are scored by the
negative mean cross-entropy of the label plus an end-of-sequence token, with the
shared prompt's key-value cache reused across candidates.

## Analyses, tables and figures

All analyses read only the saved run outputs and run on CPU:

```bash
bash scripts/run_analysis.sh
```

| Script | Paper |
|---|---|
| `analysis/main_results.py` | Table 1, Table 2 (margins over the best of Ori., CC, DCC; Wilcoxon + Holm), Table 6, task-bootstrap CIs, coverage of the demonstrations, coverage at fixed K, over-prediction of missing labels |
| `analysis/offline_analyses.py` | LOOC prior vs BC prior for missing labels, dropping a label from LOOC's prior with prompts unchanged, coverage-aware LOOC, selection rules (Table 5) and their win/tie/loss counts, BC with small and imbalanced batches (Table 4) |
| `analysis/controlled_coverage.py` | Figure 1 data: change when one label is removed, per missing label, and margins by condition |
| `analysis/budget_sweep.py` | Table 3 and Figure 2 data |
| `analysis/selection_robustness.py` | Selection rule at each demonstration budget (k = 4, 8, 16) |
| `analysis/bc_balance_check.py` | Choosing BC without test labels, from the predicted majority share |
| `analysis/make_figures.py` | Figures 1 and 2 |

Bootstrap intervals resample tasks (10,000 resamples, seed 0), so models
evaluated on the same tasks are not treated as independent.

## Repository layout

```
src/superni/run_completions_eval.py   scoring of test and calibration inputs
src/superni/compute_metrics.py        Macro-F1, RSD, BiasScore per method
src/superni/utils/                    data loading, prompt construction, scoring
src/superni/task_info/                Super-NI task metadata
scripts/                              data preparation, demonstration variants, run scripts
analysis/                             analyses for every table and figure
```

## Acknowledgements

The evaluation pipeline builds on the code released with Reif and Schwartz
(2024), *Beyond Performance: Quantifying and Mitigating Label Bias in LLMs*, and
on the Super-NaturalInstructions data loader (Wang et al., 2022).
