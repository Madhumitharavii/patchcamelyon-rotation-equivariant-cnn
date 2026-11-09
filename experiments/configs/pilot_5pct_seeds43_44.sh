#!/usr/bin/env bash
# Adds seeds 43/44 to the 5% standard-aug pilot (seed 42 is in pilot_5pct.sh) so 5% and 20% both have 3 seeds.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
for SEED in 43 44; do
  for MODEL in baseline p4; do
    $PY -m src.training.train --model $MODEL --data_fraction 0.05 --epochs 5 --batch_size 16 --lr 1e-3 \
        --aug standard --seed $SEED --cache
    $PY -m src.training.evaluate --ckpt checkpoints/${MODEL}_5pct_seed${SEED}_standard_best.pt --split valid
  done
done
$PY -m src.utils.aggregate_results
