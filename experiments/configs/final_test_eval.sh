#!/usr/bin/env bash
# FINAL TEST EVALUATION - official PCam test split, evaluated ONCE.
#
# Pre-specified final configurations (fixed BEFORE looking at test data):
#   models        : baseline, p4
#   data fractions: 0.05, 0.20 (evaluated 2026-11-08), 1.0 (added after the 100% runs were frozen)
#   seeds         : 42, 43, 44   (all three reported; no seed selection)
#   augmentation  : standard
#   checkpoint    : best validation-AUROC epoch (selection subset), as saved during training
#   threshold     : Youden J on the 4,096-patch validation TUNE subset
#                   (read from experiments/results/heldout_threshold_tuned_per_run.csv)
# Nothing (epoch, threshold, model, hyperparameter) is chosen using test data.
# Excluded from test: 5%-minimal-aug runs (single-seed exploratory ablation) and the
# classical subset baseline (exploratory, not a final configuration).
#
# Guard: a run whose test metrics already exist is NOT re-evaluated.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
for FRAC in 5 20 100; do
  for SEED in 42 43 44; do
    for MODEL in baseline p4; do
      RUN=${MODEL}_${FRAC}pct_seed${SEED}_standard
      if [[ -f experiments/results/${RUN}_eval-test_metrics.json ]]; then
        echo "[skip] ${RUN} already evaluated on test"; continue
      fi
      $PY -m src.training.evaluate --ckpt checkpoints/${RUN}_best.pt --split test
    done
  done
done
$PY -m src.utils.final_test_analysis --n_boot 2000
