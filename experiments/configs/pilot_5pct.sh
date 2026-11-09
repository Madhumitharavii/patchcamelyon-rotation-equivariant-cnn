#!/usr/bin/env bash
# One-hour MVP pilot: 5% stratified training subset, 5 epochs, bs16, lr 1e-3, seed 42.
# PILOT ONLY - not the final experiment. Model selection on a fixed 4096-patch validation subset;
# final pilot evaluation on the full validation split. The TEST split is NOT used here.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
for MODEL in baseline p4; do
  for AUG in standard minimal; do
    $PY -m src.training.train --model $MODEL --data_fraction 0.05 --epochs 5 --batch_size 16 --lr 1e-3 \
        --aug $AUG --seed 42 --cache
    $PY -m src.training.evaluate --ckpt checkpoints/${MODEL}_5pct_seed42_${AUG}_best.pt --split valid
  done
done
$PY -m src.models.classical_baseline --n_train 4000
