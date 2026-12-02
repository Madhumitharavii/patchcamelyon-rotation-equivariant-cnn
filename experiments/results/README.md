# Results summary — VALIDATION analyses (2026-11-07 → 2026-11-09)

> **This file covers validation-split results only.** Final **test** results (evaluated once per run, after the
> validation analysis was frozen) are in [`final/README.md`](final/README.md).
>
> The file grew chronologically, and the sections below are kept as written at the time:
> - a single-seed 5% pilot;
> - 20% with 3 seeds;
> - 5% with 3 seeds;
> - validation thresholds plus a slide-clustered bootstrap;
> - 100% with 3 seeds (added 2026-11-09).
>
> Remarks such as "test split not evaluated" or "pending" in the early sections describe the state *at that time*. The current
> status is in the last section.
>
> All runs used the same protocol: batch 16, Adam lr 1e-3, max 5 epochs, patience 3, selection by validation AUROC on a fixed
> 4,096-patch subset. This budget is short, and most runs were still improving or fluctuating.

## Implemented and executed
| Component | Status |
|---|---|
| Parallel MD5-verified download (all 9 Zenodo files, 8.5 GB decompressed) | done, MD5s match Zenodo API |
| Dataset audit (`dataset_audit.txt`) | done |
| Lazy HDF5 Dataset / DataLoader (num_workers=0) | done, smoke-tested |
| BaselineCNN / P4CNN / classical baseline | done, trained |
| Numerical equivariance + invariance tests | **pass** |
| Train (Adam, BCEWithLogits, early stopping, best-ckpt) + evaluate (metrics, ROC/PR/CM plots) | done |
| Grad-CAM (TP/TN/FP/FN panel) | done, qualitative only |
| Calibration (ECE/MCE/Brier/NLL, reliability diagrams) | done post hoc (2026-12-02), validation HOLD only → `calibration_robustness/` |
| Synthetic robustness sweep (brightness, hue, blur, rot90, rot45) | done post hoc (2026-12-02), validation HOLD only → `calibration_robustness/` |
| Slide (wsi) aggregation | done (proxy only, see below) |

## Dataset audit (from the actual files)
- `x`: (N, 96, 96, 3) uint8, HDF5 chunks (32,96,96,3), uncompressed; `y`: (N,1,1,1) uint8.
- N = 262,144 / 32,768 / 32,768. Positive fraction 0.5000 / 0.4995 / 0.4998.
- Meta columns: `coord_y, coord_x, tumor_patch, center_tumor_patch, wsi`. `y` equals `center_tumor_patch`
  in 100% of rows (all splits); `tumor_patch` (anywhere in patch) agrees in ≈99.7%, consistent with the
  documented central-32x32 label rule.
- Unique slides: 216 train (camelyon16_train_normal/tumor), 54 valid (same source names, held out), 129 test (camelyon16_test).
- |train∩valid| = |train∩test| = |valid∩test| = **0** → slide-disjoint per the `wsi` metadata.
- The GitHub README lists valid/test MD5s in swapped order relative to Zenodo; Zenodo values were used and matched.

## Parameter counts
BaselineCNN 389,153 · P4CNN 388,113 (parameter-matched; P4CNN uses ~4x activations/compute).

## Equivariance test (`tests/test_equivariance.py`, run with the plain Python script; pytest is not installed)
| Check | rot90 | rot180 | rot270 |
|---|---|---|---|
| Lifting layer, rel. max err (fp64) | 4.1e-16 | 5.5e-16 | 4.1e-16 |
| Group-conv layer, rel. max err (fp64) | 7.0e-16 | 8.8e-16 | 9.6e-16 |
| Full network p4 features Φ(Rx) vs R·Φ(x) (fp64) | 2.8e-15 | 3.2e-15 | 3.2e-15 |
| Non-vacuity: Φ(Rx) vs Φ(x) (should be large) | 0.41 | 0.37 | 0.41 |
| Invariant pooled features (fp64) | 3.8e-16 | 1.9e-16 | 3.8e-16 |
| MPS fp32 equivariance rel. err | 6.7e-07 | 6.3e-07 | 6.5e-07 |
| MPS fp32 |logit diff| | 2.4e-07 | 2.4e-07 | 3.6e-07 |
| Control: baseline CNN |logit(Rx)−logit(x)| (fp64) | 1.3e-03 (not invariant, as expected) | | |
Tolerance 1e-4 (fp64) / 1e-3 (fp32). **PASS.**

## MPS benchmark (`mps_benchmark.json`, synthetic train steps, img/s)
| | CPU bs16 | CPU bs32 | MPS bs16 | MPS bs32 |
|---|---|---|---|---|
| BaselineCNN | 271 | 301 | 1161 | 1188 |
| P4CNN | 114 | 122 | 394 | 435 |
In the real data loop (cached subset, bs16): baseline ≈ 800 img/s, P4 ≈ 310 img/s.

## Pilot training setup
5% class-stratified training subset (13,108 patches, seed 42), batch 16, Adam lr 1e-3, max 5 epochs,
early stopping patience 3 on val AUROC computed on a fixed stratified 4,096-patch validation subset
(seed 12345). Best checkpoint then evaluated on the **full validation split (32,768)**.
Wall-clock: baseline ≈ 75 s per run, P4 ≈ 225–230 s per run; full pilot script 13 min.

## Pilot results — full validation split (n = 32,768), threshold 0.5
| Run | best ep | Acc | Prec | Sens | Spec | F1 | AUROC | AUPRC |
|---|---|---|---|---|---|---|---|---|
| baseline, minimal aug | 1 | 0.7996 | 0.8332 | 0.7488 | 0.8504 | 0.7887 | 0.8906 | 0.8729 |
| baseline, standard aug | 1 | 0.7991 | 0.8300 | 0.7518 | 0.8463 | 0.7890 | 0.8905 | 0.8733 |
| p4, minimal aug | 4 | 0.7696 | 0.8791 | 0.6246 | 0.9143 | 0.7303 | 0.8953 | 0.8866 |
| p4, standard aug | 5 | 0.7914 | 0.8726 | 0.6821 | 0.9006 | 0.7657 | 0.9027 | 0.8999 |

Classical subset baseline (HSV hist + LBP + GLCM, 70 features, HistGradientBoosting, 4,000 train
patches; evaluated on the **4,096-patch validation subset only**, so it cannot be compared directly with the table above):
Acc 0.7935, Prec 0.8456, Sens 0.7175, Spec 0.8693, F1 0.7763, AUROC 0.8887, AUPRC 0.8918.

Slide proxy (54 validation slides, 22 with ≥1 positive PCam patch; slide score = max patch prob):
AUROC 0.808 (baseline std), 0.803 (baseline min), 0.885 (p4 std), 0.793 (p4 min). With 54 slides and
one seed these numbers are very noisy, and they are **not** Camelyon16 slide-level diagnoses.

### How to read these pilot numbers (caveats)
- In this single-seed pilot, P4CNN scores slightly higher than the baseline on AUROC/AUPRC (+0.005 to +0.012 AUROC). The baseline
  scores higher on accuracy/F1/sensitivity at the fixed 0.5 threshold. **No conclusion about the research
  question can be drawn**: one seed, no confidence intervals, and differences of this size are within plausible seed-to-seed variation.
- Training dynamics differ: the baseline's best selection-subset AUROC was at epoch 1. It early-stopped at
  epoch 4. P4 was still improving at epoch 5. The 5-epoch budget therefore favours neither model cleanly.
- Validation AUROC fluctuated between epochs for both models (e.g. baseline 0.89 → 0.86 → 0.89), which
  suggests that more epochs, LR scheduling and several seeds are needed.
- Augmentation (minimal vs standard) made little difference for the baseline at this scale.
- Grad-CAM panels (`*_gradcam.png`) are a qualitative debugging aid only.

## 20% data, 3 seeds (42/43/44), standard aug — full validation split (n = 32,768)
Config: `experiments/configs/pilot_20pct_3seeds.sh` (same protocol as 5% pilot; 52,428 training
patches; the seed changes the subset draw, init and shuffle). Per-run: `per_run_valid.csv`;
aggregate: `aggregate_valid.csv` (mean ± sample std over 3 seeds). **Still a pilot**: 5 epochs, validation only.

| Model | Acc | Prec | Sens | Spec | F1 | AUROC | AUPRC |
|---|---|---|---|---|---|---|---|
| baseline | 0.8786 ± 0.0014 | 0.9096 ± 0.0219 | 0.8413 ± 0.0253 | 0.9157 ± 0.0246 | 0.8737 ± 0.0039 | 0.9496 ± 0.0008 | 0.9527 ± 0.0014 |
| p4 | 0.8779 ± 0.0152 | 0.9091 ± 0.0492 | 0.8447 ± 0.0778 | 0.9109 ± 0.0579 | 0.8727 ± 0.0235 | 0.9563 ± 0.0032 | 0.9582 ± 0.0038 |

Per-seed AUROC: baseline 0.9506 / 0.9492 / 0.9491; p4 0.9564 / 0.9594 / 0.9530. p4 > baseline on AUROC and AUPRC for every seed. The seeds share training subsets across the two models, so the comparison is paired.
Observations (not conclusions):
- AUROC gap ≈ +0.007 (mean). The p4 minimum (0.9530) is above the baseline maximum (0.9506). With n=3 this is suggestive only; no significance test was run.
- At the fixed 0.5 threshold, the two models have essentially equal accuracy and F1. p4's operating point varies much more across seeds (sensitivity 0.758–0.909), which points to calibration/threshold instability. Threshold selection on validation is needed.
- Both models were still improving at epoch 4–5 (best epoch 4 or 5 in all runs), so the comparison is under-trained.
- Slide-proxy AUROC is 0.98–1.00 for all runs. This is saturated on 54 slides and not informative.
- Timing: seeds 42/43 took ≈355 s (baseline) and ≈850 s (p4) per run (~750 vs ~316 img/s). The seed-44 timings (4,174 s and 14,359 s) are **invalid**: the Mac was asleep on battery during those runs (confirmed in `pmset -g log`). Sleep pauses the process and does not alter the computation.
- 5% → 20% improved both models substantially (AUROC ≈0.89 → ≈0.95). The 5% numbers are single-seed, so the change in the gap between the two models across data fractions cannot be estimated yet.

## 5% vs 20%, 3 seeds each (42/43/44), standard aug — full validation split
Seeds 43/44 at 5% were run with `experiments/configs/pilot_5pct_seeds43_44.sh` (same protocol; run under
`caffeinate -i`). Each seed uses the same training subset for both models, so the differences are paired.

| Fraction | Model | Acc | F1 | AUROC | AUPRC |
|---|---|---|---|---|---|
| 5% | baseline | 0.8189 ± 0.0186 | 0.8204 ± 0.0284 | 0.8985 ± 0.0092 | 0.8830 ± 0.0092 |
| 5% | p4 | 0.8148 ± 0.0210 | 0.7989 ± 0.0294 | 0.9151 ± 0.0121 | 0.9100 ± 0.0110 |
| 20% | baseline | 0.8786 ± 0.0014 | 0.8737 ± 0.0039 | 0.9496 ± 0.0008 | 0.9527 ± 0.0014 |
| 20% | p4 | 0.8779 ± 0.0152 | 0.8727 ± 0.0235 | 0.9563 ± 0.0032 | 0.9582 ± 0.0038 |

Paired p4 − baseline differences per seed (42 / 43 / 44):
- 5%: ΔAUROC +0.0122 / +0.0183 / +0.0192 (mean +0.0166); ΔAUPRC +0.0266 / +0.0302 / +0.0244 (mean +0.0271)
- 20%: ΔAUROC +0.0058 / +0.0103 / +0.0039 (mean +0.0067); ΔAUPRC +0.0044 / +0.0091 / +0.0031 (mean +0.0055)

Observations (pilot, validation only, n = 3 seeds, no significance test):
- p4 ranks better (higher AUROC/AUPRC) in all 6 paired comparisons. The gap is larger at 5% than at 20%
  (ΔAUROC ≈ +0.017 vs +0.007). This is the direction the data-efficiency hypothesis predicts, but it is not yet
  a tested result.
- At the fixed 0.5 threshold, p4 does not win: equal accuracy, and lower F1 at 5% because sensitivity is
  consistently lower (p4 0.68–0.77 vs baseline 0.75–0.89 at 5%). Threshold/calibration must be addressed before
  any claim about operating-point performance.
- Training budget is still a confound: p4's best epoch was 5 in all 5% runs (still improving); the baseline's best was epoch 1, 4 and 4.
- Seed-to-seed spread (AUROC std ≈ 0.01 at 5%) is comparable to the 5% gap, but the gap had the same sign for every seed.

## Validation-chosen thresholds + slide-clustered paired bootstrap
Script: `src/utils/stats_analysis.py` (`--n_boot 2000`, seed 0). Outputs:
`heldout_threshold_tuned_per_run.csv`, `paired_bootstrap_slide_clustered.csv`, `paired_bootstrap_config.json`.

Protocol (test split NOT used):
- The validation split is divided into **TUNE** = the fixed 4,096-patch selection subset (seed 12345; already
  used for epoch selection) and **HOLD** = the remaining 28,672 patches from all 54 validation slides.
- Each run's threshold is chosen on TUNE with Youden's J (max sens + spec − 1). All metrics below are on HOLD.
- Paired bootstrap: 2,000 replicates, each resampling the 54 validation **slides** with replacement. Within a replicate, every model and seed is scored on the same resample.
  Δ = p4 − baseline. The "seed-mean" Δ averages the 3 per-seed Δs inside each replicate.
- `frac_boot_le_0` = share of replicates with Δ ≤ 0. It is an informal one-sided indicator, not an exact p-value.
- **Caveat:** the bootstrap measures uncertainty from the finite set of evaluation slides only. It does not
  measure training-seed variance; with 3 seeds that is shown only by the per-seed spread.

Youden thresholds (TUNE): baseline 5% 0.37/0.52/0.50, 20% 0.35/0.51/0.40; p4 5% 0.31/0.35/0.33,
20% 0.20/0.44/0.62. At 5%, p4's best threshold is consistently below 0.5, which explains its low sensitivity at 0.5.

HOLD metrics (mean ± std over 3 seeds, standard aug):
| Fraction | Model | AUROC | AUPRC | Acc @0.5 | F1 @0.5 | Acc @tuned | F1 @tuned | Sens @tuned | Spec @tuned |
|---|---|---|---|---|---|---|---|---|---|
| 5% | baseline | 0.8983 ± 0.0093 | 0.8825 ± 0.0091 | 0.8190 | 0.8206 | 0.8239 ± 0.0096 | 0.8310 ± 0.0086 | 0.8668 | 0.7811 |
| 5% | p4 | 0.9147 ± 0.0124 | 0.9097 ± 0.0113 | 0.8143 | 0.7983 | 0.8308 ± 0.0160 | 0.8348 ± 0.0165 | 0.8562 | 0.8054 |
| 20% | baseline | 0.9496 ± 0.0008 | 0.9527 ± 0.0014 | 0.8782 | 0.8734 | 0.8800 ± 0.0030 | 0.8787 ± 0.0042 | 0.8708 | 0.8892 |
| 20% | p4 | 0.9564 ± 0.0032 | 0.9584 ± 0.0037 | 0.8779 | 0.8728 | 0.8886 ± 0.0059 | 0.8882 ± 0.0056 | 0.8857 | 0.8914 |

Seed-mean paired Δ (p4 − baseline) on HOLD, slide-clustered 95% bootstrap CI:
| Fraction | ΔAUROC | ΔAUPRC | ΔAcc @tuned | ΔF1 @tuned | ΔSens @tuned | ΔSpec @tuned |
|---|---|---|---|---|---|---|
| 5% | +0.0165 [−0.0022, +0.0347] (0.043) | +0.0271 [+0.0074, +0.0589] (0.003) | +0.0069 [−0.0176, +0.0264] | +0.0038 [−0.0237, +0.0273] | −0.0105 [−0.0596, +0.0308] | +0.0244 [+0.0160, +0.0336] |
| 20% | +0.0068 [−0.0028, +0.0170] (0.085) | +0.0058 [−0.0028, +0.0172] (0.085) | +0.0085 [−0.0033, +0.0210] | +0.0094 [−0.0038, +0.0244] | +0.0149 [−0.0097, +0.0409] | +0.0022 [−0.0121, +0.0149] |
(Values in parentheses are `frac_boot_le_0`.) Per-seed CIs are in the CSV. At the seed level, only 5%/seed 43 has ΔAUROC and ΔAUPRC CIs that exclude 0.

Interpretation (validation only, pilot budget):
- After per-model thresholds are chosen on held-out validation data, p4's deficit at 0.5 disappears.
  Thresholded accuracy and F1 differences are now slightly positive, but all of their CIs include 0.
- The only seed-mean intervals that exclude 0 are **ΔAUPRC at 5%** (+0.027 [+0.007, +0.059]) and ΔSpec at 5%.
  ΔAUROC at 5% is borderline (CI just includes 0). At 20%, no interval excludes 0.
- Many metrics were examined without multiplicity correction. With 54 evaluation slides, 3 seeds and a 5-epoch
  budget, this is **suggestive evidence in the hypothesised direction (larger benefit with less data), not
  confirmation**.

## 100% training data, 3 seeds (42/43/44), standard aug — validation (added 2026-11-09)
**Run configuration.**
- Config: `experiments/configs/full_100pct_3seeds.sh`. It uses the same protocol and flags as the 20% script except
  `--data_fraction 1.0`, i.e. all 262,144 training patches.
- The seed changes initialisation, shuffling and augmentation only.
- The six runs were executed sequentially under `caffeinate -i` on AC power, with no sleep during training
  (`pmset -g log`) and no MPS/memory errors.
- Wall-clock times are in `full_100pct_runtimes.tsv`: baseline 1,746 / 1,802 / 1,794 s; p4 4,253 / 4,283 / 4,268 s.
  The total for the six runs is 5 h 02 min.
- Integrity: before the analysis was re-run, the validation analysis files were backed up locally (the backup is not published). After re-running
  `stats_analysis --n_boot 2000` and `aggregate_results`, all 5%/20% rows are **identical** to the backed-up versions; only 100%
  rows were added. Bootstrap groups are processed in sorted order, so the 100% group draws last.

Full validation split (n = 32,768), threshold 0.5:

| Model | Seed | Best epoch | AUROC | AUPRC |
|---|---|---|---|---|
| baseline | 42 / 43 / 44 | 3 / 2 / 2 | 0.9569 / 0.9460 / 0.9577 | 0.9595 / 0.9528 / 0.9598 |
| p4 | 42 / 43 / 44 | 3 / 3 / 3 | 0.9651 / 0.9549 / 0.9628 | 0.9657 / 0.9602 / 0.9660 |

**HOLD metrics** (28,672 patches; thresholds by Youden J on TUNE; mean ± std over 3 seeds).
Thresholds: baseline 0.23 / 0.21 / 0.39; p4 0.20 / 0.24 / 0.20.

| Fraction | Model | AUROC | AUPRC | Acc @0.5 | F1 @0.5 | Acc @tuned | F1 @tuned | Sens @tuned | Spec @tuned |
|---|---|---|---|---|---|---|---|---|---|
| 100% | baseline | 0.9538 ± 0.0065 | 0.9577 ± 0.0039 | 0.8704 | 0.8572 | 0.8868 ± 0.0047 | 0.8850 ± 0.0048 | 0.8720 | 0.9016 |
| 100% | p4 | 0.9612 ± 0.0052 | 0.9644 ± 0.0032 | 0.8778 | 0.8656 | 0.8985 ± 0.0032 | 0.8966 ± 0.0050 | 0.8818 | 0.9151 |

**Seed-mean paired Δ (p4 − baseline) on HOLD**, slide-clustered 95% CI (`frac_boot_le_0` in parentheses):
- ΔAUROC +0.0074 [+0.0006, +0.0166] (0.014)
- ΔAUPRC +0.0067 [+0.0017, +0.0141] (0.002)
- ΔAcc @tuned +0.0117 [+0.0028, +0.0219]
- ΔF1 @tuned +0.0116 [+0.0017, +0.0233]
- ΔSens @tuned +0.0098 [−0.0058, +0.0283]
- ΔSpec @tuned +0.0135 [+0.0062, +0.0215]

Per-seed ΔAUROC: +0.0082 / +0.0090 / +0.0051. None of the per-seed CIs clearly excludes 0.

**Validation summary across fractions** (seed-mean Δ, HOLD):

| Fraction | ΔAUROC | ΔAUPRC |
|---|---|---|
| 5% | +0.017 [−0.002, +0.035] | +0.027 [+0.007, +0.059] |
| 20% | +0.007 [−0.003, +0.017] | +0.006 [−0.003, +0.017] |
| 100% | +0.007 [+0.001, +0.017] | +0.007 [+0.002, +0.014] |

Observations (validation only):
- p4 > baseline on AUROC and AUPRC for every one of the 9 paired seed comparisons across the three fractions.
- The gap is largest at 5%; it is about the same at 20% and 100%.
- At 100%, the intervals are narrower than at 20% and just exclude 0, but the effect size is small (≈ +0.007).
- 20% → 100% improved HOLD AUROC only slightly (baseline 0.950 → 0.954, p4 0.956 → 0.961). Best epochs at 100% were 2–3,
  and selection-subset AUROC fluctuated by up to ±0.02 between epochs. The fixed lr and the 5-epoch cap therefore probably limit
  the 100% runs, so they should not be read as converged.

## Status (2026-11-09)
**Done:**
- 5% / 20% / 100% × 3 seeds × {baseline, p4}: training, validation evaluation, validation thresholds, slide-clustered bootstrap.
- A single final test evaluation of all 18 runs (`final/`).

**Not done (possible future work, outside the pre-specified protocol):**
1. Longer training with an LR schedule (the 5-epoch budget is the main limitation, especially at 100%).
2. A compute-matched baseline (wider CNN) in addition to the parameter-matched one.
3. Normalisation from training-set statistics instead of fixed 0.5/0.5.
4. ~~Robustness sweeps~~ done post hoc on validation HOLD (2026-12-02, `calibration_robustness/`). Still missing: multiple severity levels, a significance test, recalibration, and external validation.
5. More seeds (training-seed variance is not covered by the bootstrap); DeLong tests; multiplicity correction.
6. A D4 (flip + rotation) equivariant variant. 45° rotation was tested only as a single synthetic condition.
7. pytest is not installed in `.venv`; the tests run as a plain script.
