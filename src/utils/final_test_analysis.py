"""FINAL TEST RESULTS: apply validation-derived thresholds to official PCam test predictions,
summarise over seeds, run the same slide-clustered paired bootstrap used on validation, and
draw the final figures.

Inputs (must already exist):
  experiments/results/<run>_eval-test_predictions.csv     (from evaluate.py --split test)
  experiments/results/heldout_threshold_tuned_per_run.csv (validation analysis; READ ONLY)
  experiments/results/paired_bootstrap_slide_clustered.csv (validation analysis; READ ONLY)
Outputs: experiments/results/final/
Nothing here selects anything using test data: thresholds come from the validation TUNE subset.

  .venv/bin/python -m src.utils.final_test_analysis --n_boot 2000
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve  # noqa: E402

from src.utils.metrics import binary_metrics  # noqa: E402
from src.utils.reproducibility import save_json  # noqa: E402
from src.utils.stats_analysis import thr_metrics  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(ROOT, "experiments", "results")
OUT = os.path.join(RES, "final")
FRACS, SEEDS, MODELS = (0.05, 0.20, 1.0), (42, 43, 44), ("baseline", "p4")
XT = [f"{int(round(f * 100))}% train" for f in FRACS]
NF = len(FRACS)
COL = {"baseline": "#2a78d6", "p4": "#eb6834"}          # validated categorical slots 1-2
LBL = {"baseline": "Baseline CNN", "p4": "p4 CNN"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
STATS = ["auroc", "auprc", "acc", "f1", "sens", "spec"]


def run_name(model, frac, seed):
    return f"{model}_{int(round(frac * 100))}pct_seed{seed}_standard"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.title.set_color(INK)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    os.makedirs(OUT, exist_ok=True)

    val_thr = pd.read_csv(os.path.join(RES, "heldout_threshold_tuned_per_run.csv"))
    val_thr = val_thr[val_thr.aug == "standard"]
    preds, thr, rows = {}, {}, []
    for fr in FRACS:
        for s in SEEDS:
            for m in MODELS:
                key = (fr, s, m)
                df = pd.read_csv(os.path.join(RES, f"{run_name(m, fr, s)}_eval-test_predictions.csv"))
                df = df.sort_values("index").reset_index(drop=True)
                preds[key] = df
                t = float(val_thr[(val_thr.data_fraction == fr) & (val_thr.seed == s) & (val_thr.model == m)]
                          .threshold_youden.iloc[0])
                thr[key] = t
                y, p = df.y.values, df.prob.values
                mt, m05 = binary_metrics(y, p, t), binary_metrics(y, p, 0.5)
                r = {"data_fraction": fr, "seed": s, "model": m, "n_test": len(y), "threshold_from_validation": t}
                for tag, mm in (("valthr", mt), ("0.5", m05)):
                    for k in ("accuracy", "precision", "recall_sensitivity", "specificity", "f1"):
                        r[f"{k}@{tag}"] = mm[k]
                    for k, v in mm["confusion_matrix"].items():
                        r[f"{k}@{tag}"] = v
                r["auroc"], r["auprc"] = mt["auroc"], mt["auprc"]
                rows.append(r)
    per_run = pd.DataFrame(rows)
    ref = preds[(FRACS[0], SEEDS[0], MODELS[0])]
    for df in preds.values():  # all runs must score the identical patch set
        assert (df["index"].values == ref["index"].values).all()
    per_run.to_csv(os.path.join(OUT, "final_test_per_run.csv"), index=False)
    cols = ["auroc", "auprc", "accuracy@valthr", "precision@valthr", "recall_sensitivity@valthr",
            "specificity@valthr", "f1@valthr", "accuracy@0.5", "f1@0.5"]
    summ = per_run.groupby(["data_fraction", "model"])[cols].agg(["mean", "std"]).round(4)
    summ.to_csv(os.path.join(OUT, "final_test_summary.csv"))

    # ---------- slide-clustered paired bootstrap on TEST (same procedure as validation) ----------
    y_all = ref.y.values
    wsi = ref.wsi.values
    slides = np.unique(wsi)
    slide_rows = [np.flatnonzero(wsi == sl) for sl in slides]
    rng = np.random.default_rng(a.seed)

    def compute(idx, key):
        y, p = y_all[idx], preds[key].prob.values[idx]
        o = thr_metrics(y, p, thr[key])
        o["auroc"], o["auprc"] = roc_auc_score(y, p), average_precision_score(y, p)
        return o

    full = np.arange(len(y_all))
    boot_rows = []
    for fr in FRACS:
        point = {s: {k: compute(full, (fr, s, "p4"))[k] - compute(full, (fr, s, "baseline"))[k] for k in STATS}
                 for s in SEEDS}
        boot = {s: {k: [] for k in STATS} for s in list(SEEDS) + ["mean"]}
        for _ in range(a.n_boot):
            idx = np.concatenate([slide_rows[i] for i in rng.integers(0, len(slides), len(slides))])
            if len(np.unique(y_all[idx])) < 2:
                continue
            ps = {}
            for s in SEEDS:
                mp, mb = compute(idx, (fr, s, "p4")), compute(idx, (fr, s, "baseline"))
                ps[s] = {k: mp[k] - mb[k] for k in STATS}
                for k in STATS:
                    boot[s][k].append(ps[s][k])
            for k in STATS:
                boot["mean"][k].append(np.mean([ps[s][k] for s in SEEDS]))
        for s in list(SEEDS) + ["mean"]:
            for k in STATS:
                b = np.array(boot[s][k])
                est = np.mean([point[x][k] for x in SEEDS]) if s == "mean" else point[s][k]
                boot_rows.append({"data_fraction": fr, "seed": s, "metric": k,
                                  "delta_p4_minus_baseline": round(float(est), 4),
                                  "ci95_low": round(float(np.percentile(b, 2.5)), 4),
                                  "ci95_high": round(float(np.percentile(b, 97.5)), 4),
                                  "frac_boot_le_0": round(float(np.mean(b <= 0)), 4), "n_boot": len(b)})
    tboot = pd.DataFrame(boot_rows)
    tboot.to_csv(os.path.join(OUT, "final_test_paired_bootstrap_slide_clustered.csv"), index=False)
    save_json({"label": "FINAL TEST RESULTS", "split": "official PCam test (32,768 patches)",
               "n_test_slides": int(len(slides)), "runs": "5%/20%/100% x seeds 42,43,44 x {baseline,p4}, standard aug",
               "threshold": "per-run Youden J chosen on the validation TUNE subset (4,096 patches, seed 12345)",
               "bootstrap": f"slide-clustered paired, {a.n_boot} replicates, rng seed {a.seed}",
               "caveat": "Bootstrap covers test-slide sampling only, not training-seed variance (3 seeds)."},
              os.path.join(OUT, "final_test_config.json"))

    # ---------- figures ----------
    val_runs = pd.read_csv(os.path.join(RES, "heldout_threshold_tuned_per_run.csv"))
    val_runs = val_runs[val_runs.aug == "standard"]
    vboot = pd.read_csv(os.path.join(RES, "paired_bootstrap_slide_clustered.csv"))
    vboot = vboot[(vboot.aug == "standard") & (vboot.seed.astype(str) == "mean")]

    # Fig 1: data efficiency (5% / 20% / 100%), validation HOLD and test, per-seed dots + mean line
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for j, metric in enumerate(("auroc", "auprc")):
        for i, (src, dfm) in enumerate((("Validation (held-out 28,672)", val_runs), ("TEST (32,768)", per_run))):
            ax = axes[i, j]
            style(ax)
            for k, m in enumerate(MODELS):
                off = -0.04 if m == "baseline" else 0.04
                means = []
                for xi, fr in enumerate(FRACS):
                    v = dfm[(dfm.model == m) & (dfm.data_fraction == fr)][metric].values
                    ax.scatter(np.full(len(v), xi + off), v, s=22, color=COL[m], alpha=0.55, lw=0, zorder=3)
                    means.append(v.mean())
                ax.plot(np.arange(len(FRACS)) + off, means, color=COL[m], lw=2, marker="o", ms=8,
                        mec="white", mew=1.5, label=LBL[m], zorder=4)
                ax.annotate(f"{means[-1]:.3f}", (NF - 1 + off + 0.06, means[-1]), color=INK2, fontsize=8, va="center")
                ax.annotate(f"{means[0]:.3f}", (off - 0.06, means[0]), color=INK2, fontsize=8, va="center", ha="right")
            ax.set_xticks(range(NF), XT)
            ax.set_xlim(-0.45, NF - 0.55)
            ax.set_title(f"{metric.upper()} — {src}", fontsize=10)
    axes[0, 0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Data efficiency: mean of 3 seeds (line) and individual seeds (dots)", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_data_efficiency_auroc_auprc.png"), dpi=150)
    plt.close(fig)

    # Fig 2: paired difference p4 - baseline with slide-clustered 95% CIs, validation vs test
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=False)
    for j, metric in enumerate(("auroc", "auprc")):
        ax = axes[j]
        style(ax)
        ax.axhline(0, color=INK2, lw=1)
        for xi, fr in enumerate(FRACS):
            for src, dfb, off, mk in (("validation", vboot, -0.08, "o"),
                                      ("test", tboot[tboot.seed.astype(str) == "mean"], 0.08, "s")):
                r = dfb[(dfb.data_fraction == fr) & (dfb.metric == metric)].iloc[0]
                ax.errorbar(xi + off, r.delta_p4_minus_baseline,
                            yerr=[[r.delta_p4_minus_baseline - r.ci95_low], [r.ci95_high - r.delta_p4_minus_baseline]],
                            fmt=mk, color=INK if src == "test" else INK2, ms=7, capsize=4, lw=1.5,
                            mfc="white" if src == "validation" else INK, label=src if xi == 0 else None)
                left = src == "validation"
                ax.annotate(f"{r.delta_p4_minus_baseline:+.3f}",
                            (xi + off + (-0.05 if left else 0.05), r.delta_p4_minus_baseline),
                            fontsize=8, color=INK2, va="center", ha="right" if left else "left")
        ax.set_xticks(range(NF), XT)
        ax.set_xlim(-0.4, NF - 0.5)
        ax.set_title(f"Δ{metric.upper()} (p4 − baseline), seed mean, 95% slide-bootstrap CI", fontsize=9)
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_paired_delta_ci_val_vs_test.png"), dpi=150)
    plt.close(fig)

    # Fig 3: ROC and PR curves on TEST, all seeds
    fig, axes = plt.subplots(2, NF, figsize=(4.5 * NF, 8))
    for j, fr in enumerate(FRACS):
        axr, axp = axes[0, j], axes[1, j]
        style(axr)
        style(axp)
        axr.plot([0, 1], [0, 1], color=GRID, lw=1, ls="--")
        for m in MODELS:
            for s in SEEDS:
                df = preds[(fr, s, m)]
                fpr, tpr, _ = roc_curve(df.y, df.prob)
                pr, rc, _ = precision_recall_curve(df.y, df.prob)
                lab = f"{LBL[m]} (mean AUROC {per_run[(per_run.model == m) & (per_run.data_fraction == fr)].auroc.mean():.3f})" if s == 42 else None
                labp = f"{LBL[m]} (mean AUPRC {per_run[(per_run.model == m) & (per_run.data_fraction == fr)].auprc.mean():.3f})" if s == 42 else None
                axr.plot(fpr, tpr, color=COL[m], lw=1.2, alpha=0.8, label=lab)
                axp.plot(rc, pr, color=COL[m], lw=1.2, alpha=0.8, label=labp)
        axr.set(xlabel="False positive rate", ylabel="True positive rate")
        axp.set(xlabel="Recall", ylabel="Precision", ylim=(0.4, 1.01))
        axr.set_title(f"TEST ROC — {int(fr * 100)}% train, 3 seeds per model", fontsize=10)
        axp.set_title(f"TEST precision–recall — {int(fr * 100)}% train", fontsize=10)
        axr.legend(frameon=False, fontsize=8, loc="lower right")
        axp.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_test_roc_pr_curves.png"), dpi=150)
    plt.close(fig)

    # Fig 4: confusion matrices on TEST at the validation-derived threshold, every run
    fig, axes = plt.subplots(2 * NF, 3, figsize=(8.5, 5.5 * NF))
    for i, (fr, m) in enumerate([(f, m) for f in FRACS for m in MODELS]):
        for j, s in enumerate(SEEDS):
            ax = axes[i, j]
            r = per_run[(per_run.data_fraction == fr) & (per_run.model == m) & (per_run.seed == s)].iloc[0]
            mat = np.array([[r["tn@valthr"], r["fp@valthr"]], [r["fn@valthr"], r["tp@valthr"]]])
            ax.imshow(mat / mat.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
            for a_ in range(2):
                for b_ in range(2):
                    frac_row = mat[a_, b_] / mat[a_].sum()
                    ax.text(b_, a_, f"{mat[a_, b_]:,}\n{frac_row:.1%}", ha="center", va="center", fontsize=7.5,
                            color="white" if frac_row > 0.6 else INK)
            ax.set_xticks([0, 1], ["pred −", "pred +"], fontsize=7)
            ax.set_yticks([0, 1], ["true −", "true +"], fontsize=7)
            ax.set_title(f"{LBL[m]}, {int(fr * 100)}%, seed {s}\nthr={r.threshold_from_validation:.3f}", fontsize=8,
                         color=INK)
    fig.suptitle("TEST confusion matrices at validation-derived (Youden) thresholds; colour = row %", fontsize=10,
                 color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(os.path.join(OUT, "fig4_test_confusion_matrices.png"), dpi=150)
    plt.close(fig)

    pd.set_option("display.width", 250)
    print("FINAL TEST RESULTS (per run):")
    print(per_run[["data_fraction", "model", "seed", "threshold_from_validation", "accuracy@valthr",
                   "precision@valthr", "recall_sensitivity@valthr", "specificity@valthr", "f1@valthr", "auroc",
                   "auprc", "tn@valthr", "fp@valthr", "fn@valthr", "tp@valthr"]].round(4).to_string(index=False))
    print("\nFINAL TEST RESULTS (mean/std over seeds):")
    print(summ.to_string())
    print("\nFINAL TEST paired bootstrap (seed mean):")
    print(tboot[tboot.seed.astype(str) == "mean"].to_string(index=False))
    print(f"\n[saved] {OUT}")


if __name__ == "__main__":
    main()
