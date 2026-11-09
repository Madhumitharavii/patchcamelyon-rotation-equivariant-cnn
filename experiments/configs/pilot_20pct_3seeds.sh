#!/usr/bin/env bash
# 20% stratified training subset, seeds 42/43/44, standard augmentation, both CNNs.
# Same protocol as pilot_5pct.sh (bs16, Adam 1e-3, max 5 epochs, patience 3, selection on fixed
# 4096-patch val subset, final eval on the full VALID split). The seed changes BOTH the training
# subset draw and the initialisation/shuffle. TEST split is NOT used.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
for SEED in 42 43 44; do
  for MODEL in baseline p4; do
    $PY -m src.training.train --model $MODEL --data_fraction 0.20 --epochs 5 --batch_size 16 --lr 1e-3 \
        --aug standard --seed $SEED --cache
    $PY -m src.training.evaluate --ckpt checkpoints/${MODEL}_20pct_seed${SEED}_standard_best.pt --split valid
  done
done
$PY -m src.utils.aggregate_results
