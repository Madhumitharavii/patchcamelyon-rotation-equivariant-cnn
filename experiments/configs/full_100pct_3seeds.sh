#!/usr/bin/env bash
# 100% training data (all 262,144 train patches), seeds 42/43/44, standard augmentation.
# Identical protocol to pilot_5pct*.sh / pilot_20pct_3seeds.sh: bs16, Adam 1e-3, max 5 epochs,
# patience 3, best epoch by AUROC on the fixed 4,096-patch validation subset (seed 12345), then
# evaluation on the full VALID split. At 100% the seed changes initialisation/shuffling/augmentation
# only (the training set is the whole split). TEST split is NOT used here.
#
# Runs strictly sequentially (one process at a time). After each run it verifies the checkpoint,
# history JSON and validation metrics; it stops on the first failure, on any MPS/memory error, or
# if the Mac is not on AC power before a run starts. Already-completed runs are skipped (resume).
#
# Launch:  caffeinate -i bash experiments/configs/full_100pct_3seeds.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
LOG=experiments/results/full_100pct_run.log
TIMES=experiments/results/full_100pct_runtimes.tsv
[[ -f $TIMES ]] || printf "run\tstart\tend\twall_sec\tstatus\n" > "$TIMES"

for MODEL in baseline p4; do
  for SEED in 42 43 44; do
    RUN=${MODEL}_100pct_seed${SEED}_standard
    if [[ -f experiments/results/${RUN}_eval-valid_metrics.json && -f checkpoints/${RUN}_best.pt ]]; then
      echo "[skip] $RUN already complete" | tee -a "$LOG"; continue
    fi
    if ! pmset -g batt | grep -q "AC Power"; then
      echo "[STOP] not on AC power before $RUN - plug in and relaunch (completed runs are skipped)" | tee -a "$LOG"; exit 3
    fi
    START=$(date +%s); echo "[start] $RUN $(date)" | tee -a "$LOG"
    $PY -m src.training.train --model $MODEL --data_fraction 1.0 --epochs 5 --batch_size 16 --lr 1e-3 \
        --aug standard --seed $SEED --cache > "experiments/results/${RUN}_train.log" 2>&1
    RC=$?
    if [[ $RC -eq 0 ]]; then
      $PY -m src.training.evaluate --ckpt checkpoints/${RUN}_best.pt --split valid \
          > "experiments/results/${RUN}_evalvalid.log" 2>&1
      RC=$?
    fi
    END=$(date +%s)
    if grep -qiE "out of memory|MPS backend out|MTLBuffer|watchdog|Killed|Segmentation fault|bus error" \
         "experiments/results/${RUN}_train.log" "experiments/results/${RUN}_evalvalid.log" 2>/dev/null; then
      printf "%s\t%s\t%s\t%s\tHARDWARE_ERROR\n" "$RUN" "$START" "$END" "$((END-START))" >> "$TIMES"
      echo "[STOP] MPS/memory/hardware error in $RUN - see experiments/results/${RUN}_*.log" | tee -a "$LOG"
      grep -iE "out of memory|MPS backend out|MTLBuffer|watchdog|Killed|Segmentation fault|bus error" \
         "experiments/results/${RUN}_train.log" "experiments/results/${RUN}_evalvalid.log" | tail -5 | tee -a "$LOG"
      exit 2
    fi
    if [[ $RC -ne 0 ]]; then
      printf "%s\t%s\t%s\t%s\tFAILED\n" "$RUN" "$START" "$END" "$((END-START))" >> "$TIMES"
      echo "[STOP] $RUN failed (exit $RC)" | tee -a "$LOG"; tail -20 "experiments/results/${RUN}_train.log" | tee -a "$LOG"; exit 1
    fi
    if ! $PY - "$RUN" <<'EOF' 2>&1 | tee -a "$LOG"; then
import json, sys, torch, math
run = sys.argv[1]
ck = torch.load(f"checkpoints/{run}_best.pt", map_location="cpu", weights_only=False)
h = json.load(open(f"experiments/results/{run}_history.json"))
m = json.load(open(f"experiments/results/{run}_eval-valid_metrics.json"))
c = h["config"]
assert c["n_train"] == 262144 and c["data_fraction"] == 1.0, "wrong training set size"
assert c["epochs"] == 5 and c["batch_size"] == 16 and c["lr"] == 1e-3 and c["aug"] == "standard", "protocol drift"
best = max(h["history"], key=lambda r: r["val_auroc"])["epoch"]
assert ck["epoch"] == best == m["checkpoint_epoch"], "checkpoint is not the best-validation epoch"
pm = m["patch_metrics"]
assert m["split"] == "valid" and m["n"] == 32768
assert all(math.isfinite(pm[k]) for k in ("auroc", "auprc", "accuracy", "f1"))
print(f"[verified] {run}: epochs={len(h['history'])} best_epoch={best} val AUROC={pm['auroc']:.4f} "
      f"AUPRC={pm['auprc']:.4f} train_sec={c['total_train_sec']:.0f}")
EOF
      printf "%s\t%s\t%s\t%s\tVERIFY_FAILED\n" "$RUN" "$START" "$END" "$((END-START))" >> "$TIMES"
      echo "[STOP] verification failed for $RUN" | tee -a "$LOG"; exit 4
    fi
    printf "%s\t%s\t%s\t%s\tOK\n" "$RUN" "$START" "$END" "$((END-START))" >> "$TIMES"
    echo "[done] $RUN wall=$((END-START))s" | tee -a "$LOG"
  done
done
echo "[ALL SIX 100% RUNS COMPLETE] $(date)" | tee -a "$LOG"
