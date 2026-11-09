"""Evaluate a checkpoint on a PCam split; save metrics JSON/CSV, predictions, ROC/PR/confusion plots,
and (because the metadata exposes `wsi` slide ids) a patch->slide aggregation.

Default split is VALID. The official TEST split must be requested explicitly with --split test and
should only be used for the final, pre-registered evaluation.
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from src.data.dataset import PCamDataset, load_labels, load_meta, subset_indices  # noqa: E402
from src.data.preprocessing import get_transform  # noqa: E402
from src.training.train import build_model, predict  # noqa: E402
from src.utils.metrics import binary_metrics  # noqa: E402
from src.utils.reproducibility import get_device, save_json  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(ROOT, "experiments", "results")


def plots(y, p, m, prefix, title):
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    fpr, tpr, _ = roc_curve(y, p)
    ax[0].plot(fpr, tpr, label=f"AUROC={m['auroc']:.3f}")
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[0].set(xlabel="FPR", ylabel="TPR", title="ROC")
    ax[0].legend()
    pr, rc, _ = precision_recall_curve(y, p)
    ax[1].plot(rc, pr, label=f"AUPRC={m['auprc']:.3f}")
    ax[1].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall")
    ax[1].legend()
    cm = m["confusion_matrix"]
    mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    ax[2].imshow(mat, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax[2].text(j, i, str(mat[i, j]), ha="center", va="center")
    ax[2].set(xticks=[0, 1], yticks=[0, 1], xticklabels=["pred 0", "pred 1"], yticklabels=["true 0", "true 1"],
              title="Confusion matrix @0.5")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(prefix + "_curves.png", dpi=110)
    plt.close(fig)


def slide_level(pred_df):
    """Aggregate patch predictions per WSI. Slide 'label' = any positive PCam patch from that slide
    (a proxy only: PCam samples a subset of patches per slide; this is NOT the Camelyon16 slide label)."""
    g = pred_df.groupby("wsi").agg(n_patches=("y", "size"), slide_label=("y", "max"),
                                   max_prob=("prob", "max"), mean_prob=("prob", "mean"),
                                   patch_acc=("correct", "mean"))
    return g.reset_index()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="valid", choices=["valid", "test"])
    ap.add_argument("--max_n", type=int, default=None, help="stratified subset of the split (speed)")
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    device = get_device(a.device)
    model = build_model(ck["model"])
    model.load_state_dict(ck["state_dict"])
    model.to(device)

    labels = load_labels(a.split)
    idx = None if a.max_n is None else subset_indices(labels, a.max_n / len(labels), seed=777)
    ds = PCamDataset(a.split, idx, get_transform("minimal"))
    y, p, gidx = predict(model, DataLoader(ds, batch_size=a.batch_size), device)
    m = binary_metrics(y, p)
    tag = f"{cfg['run_name']}_eval-{a.split}" + (f"-n{len(ds)}" if a.max_n else "")
    prefix = os.path.join(RES, tag)
    meta = load_meta(a.split).iloc[gidx]
    pred_df = pd.DataFrame({"index": gidx, "y": y.astype(int), "prob": p, "wsi": meta["wsi"].values})
    pred_df["correct"] = ((pred_df.prob >= 0.5).astype(int) == pred_df.y)
    pred_df.to_csv(prefix + "_predictions.csv", index=False)
    sl = slide_level(pred_df)
    sl.to_csv(prefix + "_slide_level.csv", index=False)
    slide_m = binary_metrics(sl.slide_label, sl.max_prob) if sl.slide_label.nunique() == 2 else None

    out = {"run_name": cfg["run_name"], "checkpoint_epoch": ck["epoch"], "split": a.split, "n": len(ds),
           "patch_metrics": m, "slide_proxy_max_prob_metrics": slide_m, "n_slides": int(len(sl)),
           "train_config": {k: cfg[k] for k in ("model", "data_fraction", "n_train", "epochs", "batch_size",
                                                "lr", "aug", "seed", "n_params")},
           "note": ("FINAL TEST RESULT - official PCam test split, evaluated once; threshold 0.5 here, "
                    "validation-derived thresholds applied in src/utils/final_test_analysis.py")
                   if a.split == "test" else "Validation result (pilot-scale training budget)."}
    save_json(out, prefix + "_metrics.json")
    flat = {k: v for k, v in m.items() if k != "confusion_matrix"} | m["confusion_matrix"] | {"run": cfg["run_name"], "split": a.split}
    pd.DataFrame([flat]).to_csv(prefix + "_metrics.csv", index=False)
    plots(y, p, m, prefix, f"{cfg['run_name']} on {a.split} (n={len(ds)})")
    print(f"[eval] {tag}: " + ", ".join(f"{k}={m[k]:.4f}" for k in
          ("accuracy", "precision", "recall_sensitivity", "specificity", "f1", "auroc", "auprc")))
    print(f"[eval] confusion={m['confusion_matrix']}  slides={len(sl)}  slide-proxy AUROC(max prob)="
          f"{slide_m['auroc'] if slide_m else 'n/a'}")
    print(f"[saved] {prefix}_*")
    return out


if __name__ == "__main__":
    main()
