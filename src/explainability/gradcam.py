"""Minimal Grad-CAM for BaselineCNN (4D maps) and P4CNN (5D p4 maps: summed over channel AND rotation).

Saves one panel with a correctly classified positive (TP), negative (TN), a false positive and a
false negative from the VALIDATION predictions CSV produced by evaluate.py. The dashed box marks the
central 32x32 region that defines the PCam label. Grad-CAM heatmaps are a qualitative model-
debugging aid; they do NOT establish biological or clinical interpretability.

  .venv/bin/python -m src.explainability.gradcam --ckpt checkpoints/X_best.pt --pred_csv experiments/results/X_eval-valid_predictions.csv
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from src.data.dataset import PCamDataset  # noqa: E402
from src.data.preprocessing import get_transform  # noqa: E402
from src.training.train import build_model  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def gradcam(model, layer, x):
    acts, grads = {}, {}
    h1 = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0]))
    model.zero_grad()
    logit = model(x)
    logit.sum().backward()
    h1.remove()
    h2.remove()
    A, G = acts["a"], grads["g"]
    w = G.mean(dim=(-2, -1), keepdim=True)              # per (channel[, rotation]) weight
    cam = F.relu((w * A).flatten(1, -3).sum(1))          # sum over channel (and rotation) axes
    cam = F.interpolate(cam[:, None], size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    cam = cam / (cam.amax(dim=(-2, -1), keepdim=True) + 1e-8)
    return cam.detach(), torch.sigmoid(logit).detach()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--pred_csv", required=True)
    a = ap.parse_args(argv)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = build_model(ck["model"])
    model.load_state_dict(ck["state_dict"])
    model.eval()  # CPU: backward hooks are simplest/most robust there
    layer = model.features[-1]
    df = pd.read_csv(a.pred_csv)
    df["pred"] = (df.prob >= 0.5).astype(int)
    cases = {"TP": (1, 1), "TN": (0, 0), "FP": (0, 1), "FN": (1, 0)}
    picks = []
    for k, (yt, yp) in cases.items():
        sub = df[(df.y == yt) & (df.pred == yp)]
        if len(sub):
            picks.append((k, sub.sample(1, random_state=0).iloc[0]))
    ds = PCamDataset("valid", [int(r["index"]) for _, r in picks], get_transform("minimal"))
    fig, ax = plt.subplots(2, len(picks), figsize=(3 * len(picks), 6.2), squeeze=False)
    for j, (k, r) in enumerate(picks):
        x, y, _ = ds[j]
        cam, p = gradcam(model, layer, x[None])
        raw = ds.get_raw(j)
        for row in (0, 1):
            ax[row, j].imshow(raw)
            ax[row, j].add_patch(patches.Rectangle((32, 32), 32, 32, fill=False, ec="w", ls="--"))
            ax[row, j].axis("off")
        ax[1, j].imshow(cam[0], cmap="jet", alpha=0.45)
        ax[0, j].set_title(f"{k}: y={int(y)} p={p.item():.2f}\nidx={int(r['index'])}", fontsize=9)
    fig.suptitle(f"Grad-CAM ({ck['config']['run_name']}) - qualitative only", fontsize=10)
    fig.tight_layout()
    out = os.path.join(ROOT, "experiments", "results", f"{ck['config']['run_name']}_gradcam.png")
    fig.savefig(out, dpi=110)
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
