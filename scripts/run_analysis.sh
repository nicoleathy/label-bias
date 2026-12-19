#!/bin/bash
# All analyses, tables and figures from the saved run outputs (CPU only).
set -euo pipefail
python -m analysis.main_results      --run_dirs runs/*/8_shots --out_dir results/main
python -m analysis.offline_analyses  --run_dirs runs/*/8_shots --out_dir results/offline
python -m analysis.controlled_coverage --root runs_coverage --out_dir results/controlled
python -m analysis.budget_sweep      --root runs_budget --out_dir results/budget
python -m analysis.selection_robustness --root runs_budget --out_dir results/selection_budget
python -m analysis.bc_balance_check   --run_dirs runs/*/8_shots --offline results/offline --out_dir results/bc_balance
python -m analysis.make_figures      --controlled results/controlled --budget results/budget --out_dir results/figures
