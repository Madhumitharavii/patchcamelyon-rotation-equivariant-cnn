"""Calibration of baseline vs p4 on the validation HOLD set (the test split is never used).

Do predicted probabilities match observed frequencies? For every final run (5/20/100% x seeds
42/43/44 x {baseline, p4}, standard aug) this reads the saved full-validation predictions
(experiments/results/<run>_eval-valid_predictions.csv) and keeps the 28,672 HOLD patches, i.e. the
validation patches NOT used for epoch or threshold selection. No model is re-run.

Metrics (probability of the positive class p, label y):
  * ECE  = sum_b (n_b / N) * |mean(y in bin b) - mean(p in bin b)|, 15 equal-width bins on [0, 1]
  * MCE  = max_b |mean(y) - mean(p)| over non-empty bins
  * Brier = mean((p - y)^2)
  * NLL  = mean(-y log p - (1 - y) log(1 - p)), p clipped to [1e-7, 1 - 1e-7]
Paired p4 - baseline differences use the same slide-clustered paired bootstrap as stats_analysis.py
(54 validation slides resampled with replacement, 2,000 replicates, RNG seed 0).

  .venv/bin/python -m src.utils.calibration_analysis --n_boot 2000
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data.dataset import load_labels, subset_indices  # noqa: E402
from src.utils.reproducibility import save_json  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(ROOT, "experiments", "results")
OUT = os.path.join(RES, "calibration_robustness")
FRACS, SEEDS, MODELS = (0.05, 0.20, 1.0), (42, 43, 44), ("baseline", "p4")
N_BINS = 15
STATS = ("ece", "mce", "brier", "nll")
COL = {"baseline": "#2a78d6", "p4": "#eb6834"}
LBL = {"baseline": "Baseline CNN", "p4": "p4 CNN"}


def run_name(model, frac, seed):
    return f"{model}_{int(round(frac * 100))}pct_seed{seed}_standard"


def calibration(y, p, n_bins=N_BINS):
    b = np.minimum((p * n_bins).astype(int), n_bins - 1)
    n = np.bincount(b, minlength=n_bins)
    sum_p = np.bincount(b, weights=p, minlength=n_bins)
    sum_y = np.bincount(b, weights=y, minlength=n_bins)
    nz = n > 0
    gap = np.abs(sum_y[nz] / n[nz] - sum_p[nz] / n[nz])
    pc = np.clip(p, 1e-7, 1 - 1e-7)
    return {"ece": float(np.sum(n[nz] / len(y) * gap)), "mce": float(gap.max()),
            "brier": float(np.mean((p - y) ** 2)),
            "nll": float(np.mean(-(y * np.log(pc) + (1 - y) * np.log(1 - pc))))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    os.makedirs(OUT, exist_ok=True)

    yv = load_labels("valid")
    tune = np.zeros(len(yv), bool)
    tune[subset_indices(yv, 4096 / len(yv), seed=12345)] = True  # same TUNE subset as train.py
    hold = ~tune

    probs, wsi = {}, None
    for fr in FRACS:
        for s in SEEDS:
            for m in MODELS:
                df = pd.read_csv(os.path.join(RES, f"{run_name(m, fr, s)}_eval-valid_predictions.csv"))
                df = df.sort_values("index").reset_index(drop=True)
                assert (df["index"].values == np.arange(len(yv))).all() and (df.y.values == yv).all()
                probs[(fr, s, m)] = df.prob.values[hold].astype(float)
                wsi = df.wsi.values[hold] if wsi is None else wsi
    y = yv[hold].astype(float)

    rows = [{"data_fraction": fr, "seed": s, "model": m, "n_hold": int(hold.sum()), **calibration(y, probs[(fr, s, m)])}
            for fr in FRACS for s in SEEDS for m in MODELS]
    per_run = pd.DataFrame(rows)
    per_run.to_csv(os.path.join(OUT, "calibration_per_run.csv"), index=False)
    summ = per_run.groupby(["data_fraction", "model"])[list(STATS)].agg(["mean", "std"]).round(4)
    summ.to_csv(os.path.join(OUT, "calibration_summary.csv"))

    # slide-clustered paired bootstrap of the seed-mean difference p4 - baseline
    slides = np.unique(wsi)
    slide_rows = [np.flatnonzero(wsi == sl) for sl in slides]
    rng = np.random.default_rng(a.seed)
    boot_rows = []
    for fr in FRACS:
        point = np.mean([[calibration(y, probs[(fr, s, "p4")])[k] - calibration(y, probs[(fr, s, "baseline")])[k]
                          for k in STATS] for s in SEEDS], axis=0)
        reps = []
        for _ in range(a.n_boot):
            idx = np.concatenate([slide_rows[i] for i in rng.integers(0, len(slides), len(slides))])
            reps.append(np.mean([[calibration(y[idx], probs[(fr, s, "p4")][idx])[k]
                                  - calibration(y[idx], probs[(fr, s, "baseline")][idx])[k] for k in STATS]
                                 for s in SEEDS], axis=0))
        reps = np.array(reps)
        for j, k in enumerate(STATS):
            boot_rows.append({"data_fraction": fr, "metric": k, "delta_p4_minus_baseline": round(float(point[j]), 4),
                              "ci95_low": round(float(np.percentile(reps[:, j], 2.5)), 4),
                              "ci95_high": round(float(np.percentile(reps[:, j], 97.5)), 4),
                              "n_boot": len(reps)})
    boot = pd.DataFrame(boot_rows)
    boot.to_csv(os.path.join(OUT, "calibration_paired_bootstrap.csv"), index=False)
    save_json({"split": "validation HOLD (28,672 patches, 54 slides); test split not used",
               "inputs": "saved <run>_eval-valid_predictions.csv; no model re-run",
               "ece_bins": f"{N_BINS} equal-width bins on [0, 1]",
               "bootstrap": f"slide-clustered paired, {a.n_boot} replicates, rng seed {a.seed}; lower = better calibrated",
               "runs": "5%/20%/100% x seeds 42,43,44 x {baseline,p4}, standard aug"},
              os.path.join(OUT, "calibration_config.json"))

    # reliability diagrams: one panel per fraction, 3 seeds pooled per model
    fig, axes = plt.subplots(1, len(FRACS), figsize=(13.5, 4.6))
    edges = np.linspace(0, 1, N_BINS + 1)
    for ax, fr in zip(axes, FRACS):
        ax.plot([0, 1], [0, 1], color="#9c9a92", lw=1, ls="--", label="Perfect calibration")
        for m in MODELS:
            p = np.concatenate([probs[(fr, s, m)] for s in SEEDS])
            yy = np.tile(y, len(SEEDS))
            b = np.minimum((p * N_BINS).astype(int), N_BINS - 1)
            n = np.bincount(b, minlength=N_BINS)
            nz = n > 0
            conf = np.bincount(b, weights=p, minlength=N_BINS)[nz] / n[nz]
            acc = np.bincount(b, weights=yy, minlength=N_BINS)[nz] / n[nz]
            e = per_run[(per_run.data_fraction == fr) & (per_run.model == m)].ece.mean()
            ax.plot(conf, acc, marker="o", ms=4, lw=1.8, color=COL[m], label=f"{LBL[m]} (ECE {e:.3f})")
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Predicted tumour probability",
               ylabel="Observed fraction tumour", title=f"{int(round(fr * 100))}% training data")
        ax.set_xticks(edges[::3])
        ax.grid(True, color="#e4e3df", lw=0.6)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.suptitle("Reliability diagrams on validation HOLD (28,672 patches; 3 seeds pooled per model)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig6_reliability_validation.png"), dpi=150)
    plt.close(fig)

    pd.set_option("display.width", 200)
    print(summ.to_string())
    print()
    print(boot.to_string(index=False))
    print(f"[saved] {OUT}")


if __name__ == "__main__":
    main()
