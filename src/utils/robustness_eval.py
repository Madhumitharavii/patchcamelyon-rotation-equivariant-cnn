"""Synthetic robustness sweep on the validation HOLD set (the test split is never used).

Every final checkpoint (5/20/100% x seeds 42/43/44 x {baseline, p4}, standard aug) is scored on the
28,672 HOLD validation patches (validation minus the 4,096-patch TUNE subset used for epoch and
threshold selection), clean and under fixed, deterministic perturbations applied in [0, 1] pixel space
before the usual (x - 0.5) / 0.5 normalisation:

  clean          no change (sanity check: must reproduce heldout_threshold_tuned_per_run.csv AUROC)
  bright-0.1     brightness - 0.10, clipped to [0, 1]
  bright+0.1     brightness + 0.10, clipped
  hue-0.05       hue rotated by -0.05 of the hue circle (a stain-colour shift)
  hue+0.05       hue rotated by +0.05
  blur-s1        Gaussian blur, sigma 1.0 px (7x7 kernel, reflect padding): a focus / scanner shift
  rot90          rotation by 90 degrees (sanity check: p4 must be unchanged by construction)
  rot45          rotation by 45 degrees (bilinear, reflection padding): OUTSIDE the p4 symmetry group

These are SYNTHETIC stress tests on the same two-centre data, not external validation.
Thresholds are each run's validation (TUNE) Youden threshold, fixed; nothing is re-tuned per perturbation.

  .venv/bin/python -m src.utils.robustness_eval            # inference (~30 min on an M4) + tables + figure
  .venv/bin/python -m src.utils.robustness_eval --reuse    # tables + figure from the saved probabilities
"""
import argparse
import math
import os
import time

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

from src.data.dataset import load_labels, paths, subset_indices  # noqa: E402
from src.data.preprocessing import normalize, perturb_brightness  # noqa: E402
from src.training.train import build_model  # noqa: E402
from src.utils.calibration_analysis import calibration  # noqa: E402
from src.utils.reproducibility import get_device, save_json  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(ROOT, "experiments", "results")
OUT = os.path.join(RES, "calibration_robustness")
FRACS, SEEDS, MODELS = (0.05, 0.20, 1.0), (42, 43, 44), ("baseline", "p4")
CONDITIONS = ("clean", "bright-0.1", "bright+0.1", "hue-0.05", "hue+0.05", "blur-s1", "rot90", "rot45")
COL = {"baseline": "#2a78d6", "p4": "#eb6834"}
LBL = {"baseline": "Baseline CNN", "p4": "p4 CNN"}


def run_name(model, frac, seed):
    return f"{model}_{int(round(frac * 100))}pct_seed{seed}_standard"


def hue_shift(x01, shift):
    """Batched hue rotation on (N, 3, H, W) in [0, 1]; same maths as preprocessing.perturb_hue."""
    from skimage.color import hsv2rgb, rgb2hsv

    hsv = rgb2hsv(x01.permute(0, 2, 3, 1).numpy())
    hsv[..., 0] = (hsv[..., 0] + shift) % 1.0
    return torch.from_numpy(hsv2rgb(hsv)).permute(0, 3, 1, 2).float()


def gaussian_blur(x01, sigma=1.0, k=7):
    t = torch.arange(k, dtype=torch.float32) - k // 2
    g = torch.exp(-t ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    w = (g[:, None] * g[None, :]).expand(3, 1, k, k).contiguous()
    return F.conv2d(F.pad(x01, (k // 2,) * 4, mode="reflect"), w, groups=3)


def rotate(x01, degrees):
    a = math.radians(degrees)
    theta = torch.tensor([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0]]).expand(len(x01), 2, 3)
    grid = F.affine_grid(theta, x01.shape, align_corners=False)
    return F.grid_sample(x01, grid, mode="bilinear", padding_mode="reflection", align_corners=False)


def perturb(x01, cond):
    if cond == "clean":
        return x01
    if cond.startswith("bright"):
        return perturb_brightness(x01.clone(), float(cond[len("bright"):]))
    if cond.startswith("hue"):
        return hue_shift(x01, float(cond[len("hue"):]))
    if cond == "blur-s1":
        return gaussian_blur(x01, 1.0)
    if cond == "rot90":
        return torch.rot90(x01, 1, dims=(-2, -1))
    if cond == "rot45":
        return rotate(x01, 45.0)
    raise ValueError(cond)


def infer(hold_idx, device, chunk=1024, bs=256):
    with h5py.File(paths("valid")["x"], "r") as f:
        x_all = f["x"][:]
    x_hold = x_all[hold_idx]
    del x_all
    models = {}
    for fr in FRACS:
        for s in SEEDS:
            for m in MODELS:
                ck = torch.load(os.path.join(ROOT, "checkpoints", f"{run_name(m, fr, s)}_best.pt"),
                                map_location="cpu", weights_only=False)
                net = build_model(ck["model"])
                net.load_state_dict(ck["state_dict"])
                models[(fr, s, m)] = net.to(device).eval()
    probs = {(c, k): np.empty(len(hold_idx), np.float32) for c in CONDITIONS for k in models}
    t0 = time.time()
    with torch.no_grad():
        for ci, cond in enumerate(CONDITIONS):
            for start in range(0, len(x_hold), chunk):
                xb = torch.from_numpy(x_hold[start:start + chunk]).permute(0, 3, 1, 2).float().div_(255.0)
                xb = normalize(perturb(xb, cond).clamp(0.0, 1.0))
                for k, net in models.items():
                    out = [torch.sigmoid(net(xb[i:i + bs].to(device))).float().cpu() for i in range(0, len(xb), bs)]
                    probs[(cond, k)][start:start + len(xb)] = torch.cat(out).numpy()
            print(f"[{ci + 1}/{len(CONDITIONS)}] {cond} done, {time.time() - t0:.0f}s elapsed", flush=True)
    return probs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse", action="store_true", help="skip inference; load saved probabilities")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)
    os.makedirs(OUT, exist_ok=True)
    npz = os.path.join(OUT, "robustness_probs_valid_hold.npz")  # git-ignored (bulky)

    yv = load_labels("valid")
    tune = np.zeros(len(yv), bool)
    tune[subset_indices(yv, 4096 / len(yv), seed=12345)] = True
    hold_idx = np.flatnonzero(~tune)
    y = yv[hold_idx]

    if a.reuse:
        z = np.load(npz)
        probs = {(c, (float(fr), int(s), m)): z[f"{c}|{fr}|{s}|{m}"]
                 for c in CONDITIONS for fr in FRACS for s in SEEDS for m in MODELS}
    else:
        torch.manual_seed(0)
        probs = infer(hold_idx, get_device(a.device))
        np.savez_compressed(npz, **{f"{c}|{k[0]}|{k[1]}|{k[2]}": v for (c, k), v in probs.items()})

    thr = pd.read_csv(os.path.join(RES, "heldout_threshold_tuned_per_run.csv"))
    thr = thr[thr.aug == "standard"]
    rows = []
    for (cond, (fr, s, m)), p in probs.items():
        r = thr[(thr.data_fraction == fr) & (thr.seed == s) & (thr.model == m)].iloc[0]
        t = float(r.threshold_youden)
        pred = p >= t
        tp, tn = np.sum(pred & (y == 1)), np.sum(~pred & (y == 0))
        rows.append({"condition": cond, "data_fraction": fr, "seed": s, "model": m, "threshold_from_validation": t,
                     "auroc": roc_auc_score(y, p), "auprc": average_precision_score(y, p),
                     "acc@valthr": (tp + tn) / len(y), "sens@valthr": tp / np.sum(y == 1),
                     "spec@valthr": tn / np.sum(y == 0), **calibration(y.astype(float), p.astype(float))})
        if cond == "clean":  # sanity: same checkpoints, same patches as the frozen validation analysis
            assert abs(rows[-1]["auroc"] - r.auroc) < 2e-3, (fr, s, m, rows[-1]["auroc"], r.auroc)
    per_run = pd.DataFrame(rows).sort_values(["data_fraction", "model", "seed", "condition"])
    clean = per_run[per_run.condition == "clean"].set_index(["data_fraction", "seed", "model"])
    per_run["auroc_drop_vs_clean"] = [clean.loc[(r.data_fraction, r.seed, r.model), "auroc"] - r.auroc
                                      for r in per_run.itertuples()]
    per_run.to_csv(os.path.join(OUT, "robustness_per_run.csv"), index=False)
    cols = ["auroc", "auroc_drop_vs_clean", "auprc", "acc@valthr", "sens@valthr", "spec@valthr", "ece", "brier"]
    summ = per_run.groupby(["data_fraction", "condition", "model"], sort=False)[cols].agg(["mean", "std"]).round(4)
    summ.to_csv(os.path.join(OUT, "robustness_summary.csv"))
    save_json({"split": "validation HOLD (28,672 patches, 54 slides); test split not used",
               "conditions": list(CONDITIONS),
               "perturbations": "applied in [0,1] pixel space before (x-0.5)/0.5 normalisation; deterministic",
               "threshold": "each run's Youden threshold from the validation TUNE subset, not re-tuned",
               "caveat": "synthetic stress tests on two-centre Camelyon16 data; not external validation",
               "uncertainty": "mean and std over 3 training seeds; no slide bootstrap for this sweep"},
              os.path.join(OUT, "robustness_config.json"))

    # Fig 7: AUROC drop vs clean (higher = less robust), per fraction, seed mean +/- std, dots = seeds
    shown = [c for c in CONDITIONS if c != "clean"]
    fig, axes = plt.subplots(1, len(FRACS), figsize=(15, 4.6), sharey=True)
    for ax, fr in zip(axes, FRACS):
        ax.axhline(0, color="#52514e", lw=0.8)
        for m in MODELS:
            off = -0.17 if m == "baseline" else 0.17
            d = per_run[(per_run.data_fraction == fr) & (per_run.model == m)]
            mean = [d[d.condition == c].auroc_drop_vs_clean.mean() for c in shown]
            sd = [d[d.condition == c].auroc_drop_vs_clean.std() for c in shown]
            xs = np.arange(len(shown)) + off
            ax.bar(xs, mean, width=0.32, color=COL[m], alpha=0.85, label=LBL[m])
            ax.errorbar(xs, mean, yerr=sd, fmt="none", ecolor="#2b2b2b", lw=0.9, capsize=2)
            for i, c in enumerate(shown):
                v = d[d.condition == c].auroc_drop_vs_clean.values
                ax.scatter(np.full(len(v), xs[i]), v, s=8, color="#2b2b2b", zorder=3)
        ax.set_xticks(range(len(shown)), shown, rotation=35, ha="right", fontsize=8.5)
        ax.set_title(f"{int(round(fr * 100))}% training data", fontsize=10)
        ax.grid(True, axis="y", color="#e4e3df", lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("AUROC drop vs clean (lower = more robust)")
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.suptitle("Synthetic robustness on validation HOLD (28,672 patches): seed mean ± std, dots = seeds",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig7_robustness_auroc_drop_validation.png"), dpi=150)
    plt.close(fig)

    pd.set_option("display.width", 250)
    print(summ[[("auroc", "mean"), ("auroc_drop_vs_clean", "mean"), ("auroc_drop_vs_clean", "std"),
                ("ece", "mean")]].to_string())
    print(f"[saved] {OUT}")


if __name__ == "__main__":
    main()
