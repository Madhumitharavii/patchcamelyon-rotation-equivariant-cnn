"""SUBSET classical baseline: colour histogram + LBP + GLCM features -> HistGradientBoosting.

Uses a stratified subset of the training split (default 4000) and the same fixed stratified
validation subset as the CNN runs (4096, seed 12345). Not a full-dataset result.

  .venv/bin/python -m src.models.classical_baseline --n_train 4000
"""
import argparse
import json
import os
import pickle
import time

import h5py
import numpy as np
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from sklearn.ensemble import HistGradientBoostingClassifier

from src.data.dataset import load_labels, paths, subset_indices
from src.utils.metrics import binary_metrics
from src.utils.reproducibility import save_json

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FEATURE_CONFIG = {
    "colour_hist": {"space": "HSV", "bins_per_channel": 16, "range": [0, 1], "density": True},
    "lbp": {"P": 8, "R": 1, "method": "uniform", "bins": 10, "on": "grayscale"},
    "glcm": {"levels": 32, "distances": [1, 3], "angles_deg": [0, 45, 90, 135], "symmetric": True,
             "normed": True, "props": ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"],
             "aggregation": "mean over angles, per distance"},
}


def features(img: np.ndarray) -> np.ndarray:
    hsv = rgb2hsv(img)
    ch = [np.histogram(hsv[..., c], bins=16, range=(0, 1), density=True)[0] for c in range(3)]
    gray = rgb2gray(img)
    g8 = (gray * 255).astype(np.uint8)
    lbp = local_binary_pattern(g8, P=8, R=1, method="uniform")
    lbp_h = np.histogram(lbp, bins=10, range=(0, 10), density=True)[0]
    q = (g8 // 8).astype(np.uint8)  # 32 grey levels
    glcm = graycomatrix(q, distances=[1, 3], angles=np.deg2rad([0, 45, 90, 135]), levels=32, symmetric=True, normed=True)
    gl = [graycoprops(glcm, p).mean(axis=1) for p in FEATURE_CONFIG["glcm"]["props"]]
    return np.concatenate(ch + [lbp_h] + gl).astype(np.float32)


def extract(split, idx):
    with h5py.File(paths(split)["x"], "r") as f:
        X = f["x"][np.sort(idx)]
    return np.stack([features(im) for im in X])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_train", type=int, default=4000)
    ap.add_argument("--val_size", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    ytr_all, yva_all = load_labels("train"), load_labels("valid")
    tr = subset_indices(ytr_all, a.n_train / len(ytr_all), a.seed)
    va = subset_indices(yva_all, a.val_size / len(yva_all), seed=12345)
    t0 = time.time()
    Xtr, Xva = extract("train", tr), extract("valid", va)
    t_feat = time.time() - t0
    clf = HistGradientBoostingClassifier(random_state=a.seed, early_stopping=True, validation_fraction=0.1)
    t0 = time.time()
    clf.fit(Xtr, ytr_all[tr])
    t_fit = time.time() - t0
    m = binary_metrics(yva_all[va], clf.predict_proba(Xva)[:, 1])
    name = f"classical_hgb_n{len(tr)}_seed{a.seed}"
    os.makedirs(os.path.join(ROOT, "checkpoints"), exist_ok=True)
    with open(os.path.join(ROOT, "checkpoints", name + ".pkl"), "wb") as f:
        pickle.dump(clf, f)
    out = {"run_name": name, "label": "SUBSET classical baseline (pilot, not final)", "n_train": int(len(tr)),
           "n_val": int(len(va)), "n_features": int(Xtr.shape[1]), "feature_config": FEATURE_CONFIG,
           "classifier": "HistGradientBoostingClassifier(default params, early_stopping=True)",
           "feature_extraction_sec": t_feat, "fit_sec": t_fit, "val_metrics": m}
    save_json(out, os.path.join(ROOT, "experiments", "results", name + "_metrics.json"))
    print(json.dumps({k: out[k] for k in ("run_name", "n_train", "n_val", "n_features", "feature_extraction_sec", "fit_sec")}))
    print("[val] " + ", ".join(f"{k}={m[k]:.4f}" for k in ("accuracy", "precision", "recall_sensitivity",
                                                          "specificity", "f1", "auroc", "auprc")))


if __name__ == "__main__":
    main()
