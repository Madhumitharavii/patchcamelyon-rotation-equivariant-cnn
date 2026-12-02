# Calibration and synthetic robustness — VALIDATION HOLD only (added 2026-12-02)

Post-hoc analyses of the 18 final runs (5% / 20% / 100% × seeds 42/43/44 × {baseline, p4}, `standard` aug).
They were added after the main study and were **not** part of the pre-specified protocol.

- **Split.** Validation HOLD only: the 28,672 validation patches (54 slides) that were *not* used for epoch or threshold
  selection. The 4,096-patch TUNE subset is excluded. **The test split is not used.**
- **Thresholds.** Each run's Youden threshold from TUNE (`../heldout_threshold_tuned_per_run.csv`). They are never re-tuned
  on perturbed data.
- **Uncertainty.** Calibration differences use the slide-clustered paired bootstrap (2,000 reps, RNG seed 0). The robustness
  sweep reports the mean ± std over 3 training seeds only: no bootstrap and no significance test.

## Reproduce
```bash
.venv/bin/python -m src.utils.calibration_analysis --n_boot 2000   # reads saved validation predictions; no model re-run
.venv/bin/python -m src.utils.robustness_eval                       # re-runs all 18 checkpoints on 8 conditions (~70 min on M4/MPS)
.venv/bin/python -m src.utils.robustness_eval --reuse               # rebuild tables/figure from the saved .npz
```

## Files
| File | Content |
|---|---|
| `calibration_per_run.csv`, `calibration_summary.csv` | ECE (15 equal-width bins), MCE, Brier, NLL per run / mean ± std over seeds |
| `calibration_paired_bootstrap.csv` | p4 − baseline seed-mean difference with 95% slide-clustered CI |
| `fig6_reliability_validation.png` | reliability diagrams, 3 seeds pooled per model |
| `robustness_per_run.csv`, `robustness_summary.csv` | AUROC, AUPRC, acc/sens/spec at the validation threshold, ECE/Brier/NLL/MCE, AUROC drop vs clean |
| `fig7_robustness_auroc_drop_validation.png` | AUROC drop vs clean per condition (mean ± std, dots = seeds) |
| `*_config.json` | exact settings |
| `robustness_probs_valid_hold.npz` | raw probabilities (git-ignored, 14 MB) |

## 1. Calibration

| Fraction | Model | ECE | MCE | Brier | NLL |
|---|---|---|---|---|---|
| 5% | baseline | 0.062 ± 0.014 | 0.118 | 0.131 | 0.426 |
| 5% | p4 | 0.070 ± 0.009 | 0.198 | 0.126 | 0.390 |
| 20% | baseline | 0.033 ± 0.010 | 0.123 | 0.089 | 0.298 |
| 20% | p4 | 0.050 ± 0.035 | 0.210 | 0.089 | 0.296 |
| 100% | baseline | 0.069 ± 0.034 | 0.250 | 0.095 | 0.309 |
| 100% | p4 | 0.080 ± 0.025 | 0.329 | 0.091 | 0.306 |

Paired p4 − baseline, 95% slide-clustered CI:

| Fraction | ΔECE | ΔBrier |
|---|---|---|
| 5% | +0.007 [−0.066, +0.051] | −0.005 [−0.030, +0.020] |
| 20% | +0.016 [−0.001, +0.030] | −0.000 [−0.010, +0.011] |
| 100% | +0.011 [−0.005, +0.022] | −0.003 [−0.014, +0.006] |

- **Similar calibration.** No ECE or Brier difference excludes zero. p4 has a slightly higher ECE point estimate and a
  slightly lower Brier/NLL at every fraction.
- **MCE.** p4's MCE is higher, and the CI excludes zero at 20% and 100%. MCE is set by single sparse bins, so it is noisy.
- **Under-confidence.** Both models' reliability curves lie *above* the diagonal at low and middle probabilities: the observed
  tumour rate is higher than predicted. This is consistent with the Youden thresholds being below 0.5. No temperature
  scaling or other recalibration was applied.

## 2. Synthetic robustness

The perturbations are deterministic and applied in [0, 1] pixel space before the `(x − 0.5)/0.5` normalisation:

| Condition | Perturbation |
|---|---|
| `bright±0.1` | add ±0.1 to all channels, then clip |
| `hue±0.05` | shift HSV hue by ±0.05 |
| `blur-s1` | Gaussian blur, σ = 1, 7×7 kernel, reflect padding |
| `rot90` | 90° rotation; a sanity check, because training used k·90° augmentation |
| `rot45` | 45° bilinear rotation with reflection padding; outside the p4 group |

AUROC drop vs clean (mean ± std over 3 seeds; lower = more robust):

| Fraction | Model | clean AUROC | bright−0.1 | bright+0.1 | hue−0.05 | hue+0.05 | blur σ=1 | rot45 | mean of 5 photometric |
|---|---|---|---|---|---|---|---|---|---|
| 5% | baseline | 0.898 | 0.059 | 0.090 | 0.042 | 0.024 | 0.047 | 0.014 | 0.052 ± 0.007 |
| 5% | p4 | 0.915 | 0.039 | 0.044 | 0.042 | 0.038 | 0.057 | 0.009 | 0.044 ± 0.011 |
| 20% | baseline | 0.950 | 0.061 | 0.045 | 0.063 | 0.044 | 0.103 | 0.024 | 0.063 ± 0.011 |
| 20% | p4 | 0.956 | 0.033 | 0.035 | 0.036 | 0.040 | 0.077 | 0.010 | 0.044 ± 0.003 |
| 100% | baseline | 0.954 | 0.052 | 0.104 | 0.059 | 0.100 | 0.128 | 0.011 | 0.089 ± 0.022 |
| 100% | p4 | 0.961 | 0.051 | 0.054 | 0.054 | 0.165 | 0.066 | 0.017 | 0.078 ± 0.034 |

- **Sanity checks.** Clean AUROC reproduces the saved validation results; the script asserts agreement within 2e-3. p4's
  rot90 drop is 1.2e-8, i.e. exactly invariant, as designed. The baseline drifts by at most 0.0031 AUROC, since it saw 90° rotations
  in training.
- **Rotation by 45°**, outside the group, costs both models little: AUROC drops of 0.009–0.024. p4 drops less at 5% and
  20%, and slightly more at 100%.
- **Photometric shifts and blur** are the main weakness for both models, with AUROC drops of 0.02–0.17.
  - Averaged over the 5 photometric conditions, p4 drops less at every fraction.
  - The seed ranges separate clearly only at 20%: 0.044 ± 0.003 vs 0.063 ± 0.011.
  - At 5% and 100% the ranges overlap.
  - No significance test was run, so this is a tendency, not a demonstrated effect.
- **Seed instability.** At 100%, `hue+0.05` gives very different results across seeds. AUROC ranges 0.61–0.91 for p4 and
  0.77–0.94 for the baseline, so a single run's robustness is unreliable.
- **More data did not mean more robust.** The 100% runs have the largest photometric drops. They also had the fewest epochs
  (best epochs 2–3), so this may reflect undertraining rather than data size.
- **Threshold.** At the fixed validation threshold, perturbations mostly reduce **sensitivity**. For example, at 20% blur
  sensitivity falls from 0.87/0.89 to 0.51/0.59 (baseline/p4), while specificity changes little.

## Caveats
- These are synthetic perturbations of two-centre Camelyon16 data. They are **not** external validation and do not
  measure real scanner or staining shift.
- Each condition has a single severity level; there is no dose–response curve.
- There are 3 seeds, no bootstrap for robustness, and no correction for multiple comparisons.
