# Data-Efficient Rotation-Equivariant CNNs for Slide-Disjoint Lymph Node Metastasis Detection (PCam)

## Overview
**Overview.** This project investigates whether explicitly encoding 90° rotational symmetry with a p4 group-equivariant CNN
can improve data efficiency for lymph node metastasis classification. A parameter-matched CNN baseline and p4 CNN are
compared on PatchCamelyon using 5%, 20%, and 100% of the training data, with slide-disjoint evaluation and three random seeds.

## Research question
**Research question.** Does explicitly building in 90° rotation equivariance improve the data efficiency and
generalisation of lightweight CNNs for histopathology metastasis classification?

We compare a from-scratch CNN with a parameter-matched p4 (C4 rotation) group-equivariant CNN on
PatchCamelyon, trained on 5%, 20% and 100% of the training split with three seeds each, then evaluated once
on the official held-out test split.

**Why this matters.** Rotation-equivariant models encode 90° rotational symmetry directly into the network, potentially
reducing the amount of training data required to learn equivalent visual patterns.

## Main findings (stated only as far as the measurements support)
**Key result.** On the final test set, p4 had a higher seed-mean AUROC and AUPRC than the parameter-matched baseline at all
three training fractions. The difference was clearly non-zero at 5% and 100%, but not at 20%, where both confidence
intervals include zero. The clearest evidence for improved data efficiency was at 5% training data, where test AUPRC
improved by **+0.028 [+0.016, +0.044]**.

### Detailed results
Seed-mean paired differences (p4 − baseline) with 95% slide-clustered bootstrap CIs; validation = held-out validation
patches, test = official PCam test split.

| | 5% training data | 20% training data | 100% training data |
|---|---|---|---|
| Validation, seed-mean ΔAUPRC (p4 − baseline), 95% slide-bootstrap CI | **+0.027 [+0.007, +0.059]** | +0.006 [−0.003, +0.017] | +0.007 [+0.002, +0.014] |
| Validation, ΔAUROC | +0.017 [−0.002, +0.035] | +0.007 [−0.003, +0.017] | +0.007 [+0.001, +0.017] |
| **Final test**, ΔAUPRC | **+0.028 [+0.016, +0.044]** | +0.009 [−0.001, +0.021] | +0.015 [+0.009, +0.023] |
| **Final test**, ΔAUROC | **+0.019 [+0.009, +0.030]** | +0.009 [−0.003, +0.021] | +0.015 [+0.007, +0.024] |
| Final test AUROC, baseline → p4 (mean of 3 seeds) | 0.874 → 0.893 | 0.924 → 0.932 | 0.918 → 0.933 |

### Interpretation
- **5% data.** p4 shows its largest advantage here. The 5% AUPRC interval excludes zero on validation and on the final test set,
  and the 5% test AUROC, accuracy and F1 intervals also exclude zero.
- **20% data.** The differences are smaller and not clearly distinguishable from zero.
- **100% data.**
  - p4 is again ahead, but the effect is small: about +0.007 on validation, with CIs that only just exclude zero.
  - The test effect (+0.015) is driven mostly by one seed; per-seed test ΔAUROC is +0.009 / −0.001 / +0.036.
  - The baseline's test AUROC at 100% is slightly *lower* than at 20%. With a 5-epoch, fixed-lr budget the 100% runs peaked at
    epoch 2–3 and are probably not converged, so the 100% comparison is the least reliable of the three.
- **Across fractions.** The benefit does not shrink monotonically with more data (test: 5% > 100% > 20%). It is largest in the
  low-data regime.
- **Overall.** The results provide suggestive evidence that explicitly encoding 90° rotation equivariance can improve data
  efficiency, with the clearest benefit observed at 5% training data. However, the evidence is not definitive given the
  three training seeds, five-epoch training budget, slide-clustered confidence intervals, and lack of multiplicity correction.
- **No clinical validity is claimed.** These are patch-level results on a research benchmark.

**Full tables:** `experiments/results/README.md` (validation) and `experiments/results/final/README.md` (FINAL TEST).

### Calibration and synthetic robustness (validation HOLD only; post-hoc, added 2026-12-02)
These analyses use only the 28,672 held-out validation patches. The test split was not used.
- **Calibration.** ECE, MCE, Brier, NLL and reliability diagrams were computed.
  - The two models are similarly calibrated. No p4 − baseline difference in ECE or Brier excludes zero in the slide-bootstrap CIs.
  - Seed-mean ECE was 0.03–0.08 for both models.
  - Both models under-predict tumour probability at low and middle scores.
- **Robustness.** The sweep used brightness ±0.1, hue ±0.05, Gaussian blur σ=1, and 90°/45° rotation, with validation thresholds fixed.
  - p4 is exactly invariant to 90° rotation (AUROC change 1e-8).
  - A 45° rotation costs both models ≤0.024 AUROC.
  - Photometric shifts and blur are the main weakness, costing 0.02–0.17 AUROC and mostly reducing sensitivity.
  - p4's average photometric drop is lower at every fraction, but the seed ranges separate only at 20%, and one 100% seed of
    each model is very unstable under hue +0.05.
  - These are synthetic tests with 3 seeds and no significance test; they are not external validation.

Details: `experiments/results/calibration_robustness/README.md`.

## Dataset: PatchCamelyon (PCam)
- Repo https://github.com/basveeling/pcam · data https://zenodo.org/records/2546921 (MIT licence).
- Veeling, Linmans, Winkens, Cohen, Welling. *Rotation Equivariant CNNs for Digital Pathology*, MICCAI 2018
  (arXiv:1806.03962). Derived from Camelyon16: Ehteshami Bejnordi et al., JAMA 318(22), 2017.
- 96×96 RGB patches; 262,144 train / 32,768 valid / 32,768 test; label = tumour in the **central 32×32 px**.
- Audit (`experiments/results/dataset_audit.txt`): 216 / 54 / 129 unique `wsi` and **zero slide overlap**
  between splits according to the metadata; `y` agrees with `center_tumor_patch` in 100% of rows.

## Setup and reproduction
### 1. Environment (Python 3.10; tested with 3.10.11, PyTorch 2.14.1, Apple M4 / MPS)
```bash
python3.10 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -c "import torch; print(torch.__version__, torch.backends.mps.is_available())"
```
The device is MPS if available, otherwise CPU (`src/utils/reproducibility.py`). CUDA is not assumed.

### 2. Obtain PCam (~8 GB download, 8.5 GB unpacked, into `data/raw/`)
```bash
.venv/bin/python src/data/download_pcam.py --workers 16
```
The downloader uses parallel HTTP range requests (Zenodo throttles single connections), resumes after interruption,
checks MD5s against the Zenodo API, and gunzips the files.

### 3. Dataset audit
```bash
.venv/bin/python -m src.data.audit_dataset
```

### 4. Tests (p4 equivariance and invariance)
```bash
.venv/bin/python tests/test_equivariance.py
```

### 5. Training (validation experiments, exactly as run)
```bash
bash experiments/configs/pilot_5pct.sh             # 5% seed 42 (+ minimal-aug ablation, classical baseline)
bash experiments/configs/pilot_5pct_seeds43_44.sh  # 5% seeds 43, 44
bash experiments/configs/pilot_20pct_3seeds.sh     # 20% seeds 42, 43, 44
caffeinate -i bash experiments/configs/full_100pct_3seeds.sh   # 100%: 6 sequential runs, ~5 h on an M4 Air (AC power)
```
Single run: `.venv/bin/python -m src.training.train --model {baseline,p4} --data_fraction 0.05 --seed 42 --aug standard --epochs 5 --cache`.
On a laptop, prevent sleep during long runs (`caffeinate -i ...` on macOS).

### 6. Evaluation and analysis
```bash
.venv/bin/python -m src.training.evaluate --ckpt checkpoints/<run>_best.pt --split valid   # per-run validation eval
.venv/bin/python -m src.utils.aggregate_results                                         # seed aggregation
.venv/bin/python -m src.utils.stats_analysis --n_boot 2000                              # val thresholds + bootstrap
bash experiments/configs/final_test_eval.sh                                             # FINAL test (run once)
```
Calibration and robustness (validation HOLD only; test split not used):
```bash
.venv/bin/python -m src.utils.calibration_analysis --n_boot 2000   # ECE/MCE/Brier/NLL + reliability diagrams from saved predictions
.venv/bin/python -m src.utils.robustness_eval                       # 18 checkpoints x 8 perturbation conditions (~70 min on M4/MPS)
```
Grad-CAM: `.venv/bin/python -m src.explainability.gradcam --ckpt <ckpt> --pred_csv <run>_eval-valid_predictions.csv`.

### Exact configuration
| Setting | Value |
|---|---|
| Seeds | 42, 43, 44. The seed sets the training-subset draw (5%/20%), initialisation and shuffling |
| Training subsets | class-stratified 5% (13,108) and 20% (52,428) of the train split; 100% = all 262,144 |
| Optimiser / loss | Adam, lr 1e-3, BCEWithLogitsLoss, batch 16, max 5 epochs, early-stopping patience 3 |
| Augmentation (`standard`) | random h-flip, v-flip and k·90° rotation; normalisation (x−0.5)/0.5 |
| Model selection | best epoch by AUROC on a fixed 4,096-patch stratified validation subset (seed 12345) |
| Threshold | Youden J on that same 4,096-patch subset (TUNE); validation metrics reported on the other 28,672 |
| Bootstrap | paired, slide-clustered, 2,000 replicates, RNG seed 0 (54 validation / 129 test slides) |
| Test split | used once per run, by `final_test_eval.sh`, after validation results were frozen (5%/20% on 2026-11-08, 100% on 2026-11-09) |

Checkpoints, thresholds, hyperparameters and model choices were all fixed using validation data only; the test split was never used for any selection.

MPS kernels are not guaranteed to be bitwise deterministic, so reruns may differ slightly numerically.

## Models
| Model | File | Trainable params |
|---|---|---|
| Baseline CNN: 4×[conv3×3–BN–ReLU] (32/64/128/256), 3 max-pools, global average pool, linear | `src/models/baseline_cnn.py` | 389,153 |
| p4 CNN: lifting conv + 3 p4 group convs (16/32/64/128), BN shared over rotations, max over rotations + global average pool, linear | `src/models/rotation_equivariant.py` | 388,113 |
| Classical subset baseline (HSV hist + LBP + GLCM → HistGradientBoosting); exploratory | `src/models/classical_baseline.py` | – |

The two CNNs are parameter-matched, **not compute-matched**. Each p4 channel holds 4 orientation maps, giving about 4× the
activations (training throughput on MPS: about 750 vs 315 img/s).

### Equivariance vs invariance
p4 feature maps have shape `(B, C, 4, H, W)`. Rotating the input by 90° rotates every map **and** cyclically shifts the
rotation axis. Intermediate layers are **equivariant**, `Φ(Rx) = R·Φ(x)`. After max-pooling over rotations and global average pooling,
the classifier is **invariant**, `Ψ(Rx) = Ψ(x)`. `tests/test_equivariance.py` verifies both numerically for 90°, 180° and 270°.
Max relative error is 3.2e-15 in float64 and 6.7e-7 on MPS float32. A control confirms the baseline CNN is not invariant.
Exactness relies on odd kernels with symmetric padding, 2×2 pooling on even sizes (96→48→24→12) and BatchNorm shared over the
rotation axis. The invariance holds only for multiples of 90°.

## Limitations
- **PCam characteristics.** Patches are sampled with a stochastic **hard-negative mining** scheme (a small CNN) and balanced
  ~50/50. The label depends only on the central 32×32 region. Neither distribution matches real slide prevalence, so
  patch-level metrics do not transfer to clinical slide-level performance.
- **Two-centre origin.** Camelyon16 slides come from 2 centres, so scanner and staining diversity is limited.
- **Compute not matched.** p4 used about 2.4× the training wall-clock of the baseline (100%: about 71 vs 30 min per run).
- **Limited slides.** Intervals rest on 54 validation and 129 test slides. Slide-level proxy metrics (in the per-run outputs) are coarse.
- **Three random seeds.** The bootstrap CIs capture evaluation-slide sampling only, not training-seed variance.
- **Limited training.** Training ran at most 5 epochs with a fixed learning rate.
  - At 5% and 20%, most runs peaked at epoch 4–5 and were likely still improving.
  - At 100%, the best epochs were 2–3 and validation AUROC fluctuated between epochs, so the single-checkpoint results are noisy.
  - The 100% numbers should not be read as converged performance.
- **Multiple comparisons.** Many metrics were examined without correction.
- **Synthetic robustness only.** The robustness sweep (brightness, hue, blur, rotation; one severity each) is synthetic and was
  run post hoc on validation HOLD with 3 seeds and no significance test. Synthetic perturbation is not external validation.
- **No recalibration.** Calibration was measured but not corrected (no temperature scaling).
- **No external validation.** Data from other centres or datasets was not evaluated.
- Grad-CAM is a qualitative debugging aid and carries no biological or clinical meaning.

## Repository layout
```
src/data/          download_pcam.py, audit_dataset.py, dataset.py (lazy HDF5), preprocessing.py
src/models/        baseline_cnn.py, rotation_equivariant.py, classical_baseline.py
src/training/      train.py, evaluate.py
src/utils/         metrics.py, reproducibility.py, aggregate_results.py, stats_analysis.py,
                   final_test_analysis.py, benchmark.py, calibration_analysis.py, robustness_eval.py
src/explainability gradcam.py
tests/             test_equivariance.py
experiments/configs/  exact run scripts
experiments/results/  validation summaries (README.md, CSV/JSON); final/ = FINAL TEST results and figures
                      calibration_robustness/ = post-hoc calibration + synthetic robustness (validation HOLD only)
```
Data, checkpoints, per-run prediction CSVs and logs are git-ignored (see `.gitignore`).
