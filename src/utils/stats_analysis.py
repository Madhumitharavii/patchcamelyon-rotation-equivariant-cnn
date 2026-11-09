"""Validation-chosen thresholds + slide-clustered paired bootstrap for p4 vs baseline.

Data split inside VALID (the test split is never used):
  * TUNE  = the fixed 4,096-patch stratified selection subset (seed 12345) already used for epoch
            selection in train.py. Thresholds are chosen here.
  * HOLD  = the remaining 28,672 validation patches. All reported metrics come from here, so the
            threshold is never chosen on the patches it is evaluated on.

Threshold rule: Youden's J (maximise sensitivity + specificity - 1) on TUNE.

Paired bootstrap: for each (data_fraction, aug, seed) where both models exist, both models are
scored on the same HOLD patches. Resampling unit = slide (wsi), because patches from one slide are
correlated. Every replicate resamples the 54 validation slides once (with replacement) and evaluates
every model/seed on that same resample. This gives
  * per-seed CIs for Delta = p4 - baseline, and
  * a CI for the seed-averaged Delta (mean over the 3 seeds).
The bootstrap captures uncertainty from the finite set of evaluation slides ONLY. With 3 seeds, it does not
capture training (seed) variance; that is reported separately as the per-seed spread.

  .venv/bin/python -m src.utils.stats_analysis --n_boot 2000
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from src.data.dataset import load_labels, subset_indices
from src.utils.metrics import binary_metrics
from src.utils.reproducibility import save_json

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(ROOT, "experiments", "results")


def youden_threshold(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    j = tpr - fpr
    return float(min(thr[np.argmax(j)], 1.0))


def thr_metrics(y, p, t):
    pred = p >= t
    tp = np.sum(pred & (y == 1)); tn = np.sum(~pred & (y == 0))
    fp = np.sum(pred & (y == 0)); fn = np.sum(~pred & (y == 1))
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    return {"acc": (tp + tn) / len(y), "f1": 2 * prec * rec / max(prec + rec, 1e-12),
            "sens": rec, "spec": tn / max(tn + fp, 1)}


def load_runs():
    runs = {}
    for f in glob.glob(os.path.join(RES, "*_eval-valid_predictions.csv")):
        name = os.path.basename(f).replace("_eval-valid_predictions.csv", "")
        cfg = json.load(open(os.path.join(RES, f"{name}_eval-valid_metrics.json")))["train_config"]
        df = pd.read_csv(f).sort_values("index").reset_index(drop=True)
        runs[(cfg["data_fraction"], cfg["aug"], cfg["seed"], cfg["model"])] = df
    return runs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    yv = load_labels("valid")
    tune_idx = subset_indices(yv, 4096 / len(yv), seed=12345)  # identical to train.py selection subset
    runs = load_runs()
    any_df = next(iter(runs.values()))
    assert (any_df["index"].values == np.arange(len(yv))).all(), "expected full-validation predictions"
    is_tune = np.zeros(len(yv), bool)
    is_tune[tune_idx] = True
    hold = ~is_tune
    y_h = yv[hold]
    wsi_h = any_df["wsi"].values[hold]
    slides = np.unique(wsi_h)
    slide_rows = [np.flatnonzero(wsi_h == s) for s in slides]

    # ---------- 1) thresholds on TUNE, metrics on HOLD ----------
    rows, probs_h, thr = [], {}, {}
    for key, df in sorted(runs.items()):
        p = df["prob"].values
        t = youden_threshold(yv[is_tune], p[is_tune])
        thr[key] = t
        probs_h[key] = p[hold]
        m05 = binary_metrics(y_h, p[hold], 0.5)
        mt = binary_metrics(y_h, p[hold], t)
        fr, aug, seed, model = key
        rows.append({"data_fraction": fr, "aug": aug, "seed": seed, "model": model, "threshold_youden": round(t, 4),
                     "n_hold": int(hold.sum()), "auroc": m05["auroc"], "auprc": m05["auprc"],
                     "acc@0.5": m05["accuracy"], "f1@0.5": m05["f1"], "sens@0.5": m05["recall_sensitivity"],
                     "spec@0.5": m05["specificity"], "acc@tuned": mt["accuracy"], "f1@tuned": mt["f1"],
                     "sens@tuned": mt["recall_sensitivity"], "spec@tuned": mt["specificity"]})
    per_run = pd.DataFrame(rows)
    per_run.to_csv(os.path.join(RES, "heldout_threshold_tuned_per_run.csv"), index=False)

    # ---------- 2) slide-clustered paired bootstrap ----------
    groups = {}
    for (fr, aug, seed, model) in runs:
        if (fr, aug, seed, "p4") in runs and (fr, aug, seed, "baseline") in runs:
            groups.setdefault((fr, aug), set()).add(seed)
    rng = np.random.default_rng(a.seed)
    stats = ["auroc", "auprc", "acc", "f1", "sens", "spec"]

    def compute(idx, key):
        y, p = y_h[idx], probs_h[key][idx]
        out = thr_metrics(y, p, thr[key])
        out["auroc"] = roc_auc_score(y, p)
        out["auprc"] = average_precision_score(y, p)
        return out

    summary = []
    for (fr, aug), seeds in sorted(groups.items()):
        seeds = sorted(seeds)
        full = np.arange(len(y_h))
        point = {s: {k: compute(full, (fr, aug, s, "p4"))[k] - compute(full, (fr, aug, s, "baseline"))[k]
                     for k in stats} for s in seeds}
        boot = {s: {k: [] for k in stats} for s in seeds + ["mean"]}
        for _ in range(a.n_boot):
            pick = rng.integers(0, len(slides), len(slides))
            idx = np.concatenate([slide_rows[i] for i in pick])
            if len(np.unique(y_h[idx])) < 2:
                continue
            per_seed = {}
            for s in seeds:
                mp, mb = compute(idx, (fr, aug, s, "p4")), compute(idx, (fr, aug, s, "baseline"))
                per_seed[s] = {k: mp[k] - mb[k] for k in stats}
                for k in stats:
                    boot[s][k].append(per_seed[s][k])
            for k in stats:
                boot["mean"][k].append(np.mean([per_seed[s][k] for s in seeds]))
        for s in seeds + ["mean"]:
            for k in stats:
                b = np.array(boot[s][k])
                est = np.mean([point[x][k] for x in seeds]) if s == "mean" else point[s][k]
                summary.append({"data_fraction": fr, "aug": aug, "seed": s, "metric": k,
                                "delta_p4_minus_baseline": round(float(est), 4),
                                "ci95_low": round(float(np.percentile(b, 2.5)), 4),
                                "ci95_high": round(float(np.percentile(b, 97.5)), 4),
                                "frac_boot_le_0": round(float(np.mean(b <= 0)), 4), "n_boot": len(b)})
    summ = pd.DataFrame(summary)
    summ.to_csv(os.path.join(RES, "paired_bootstrap_slide_clustered.csv"), index=False)
    save_json({"tune_set": "fixed 4096-patch validation selection subset (seed 12345)",
               "hold_set_n": int(hold.sum()), "n_slides_hold": int(len(slides)), "threshold_rule": "Youden J on tune set",
               "bootstrap": f"slide-clustered, paired, {a.n_boot} replicates, seed {a.seed}",
               "metrics_at_threshold": "acc/f1/sens/spec use each model's own tuned threshold",
               "caveat": "Bootstrap covers evaluation-slide sampling only; not training-seed variance (3 seeds)."},
              os.path.join(RES, "paired_bootstrap_config.json"))
    pd.set_option("display.width", 250)
    print(per_run.round(4).to_string(index=False))
    print()
    print(summ[summ.seed.astype(str) == "mean"].to_string(index=False))


if __name__ == "__main__":
    main()
