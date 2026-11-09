"""Train BaselineCNN or P4CNN on PCam with configurable data fraction / augmentation.

Model selection uses the VALIDATION split only (AUROC on a fixed stratified validation subset).
The official test split is never touched here.

Example (5% pilot):
  .venv/bin/python -m src.training.train --model p4 --data_fraction 0.05 --epochs 3 --aug standard
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import PCamDataset, load_labels, subset_indices
from src.data.preprocessing import get_transform
from src.models.baseline_cnn import BaselineCNN
from src.models.rotation_equivariant import P4CNN
from src.utils.metrics import binary_metrics
from src.utils.reproducibility import count_parameters, environment_info, get_device, save_json, set_seed

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODELS = {"baseline": BaselineCNN, "p4": P4CNN}


def build_model(name):
    return MODELS[name]()


def run_name(model, fraction, seed, aug, tag=""):
    pct = f"{fraction*100:g}pct"
    return f"{model}_{pct}_seed{seed}_{aug}" + (f"_{tag}" if tag else "")


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, ys, idx = [], [], []
    for x, y, i in tqdm(loader, desc="eval", leave=False):
        probs.append(torch.sigmoid(model(x.to(device))).float().cpu())
        ys.append(y)
        idx.append(i)
    return torch.cat(ys).numpy(), torch.cat(probs).numpy(), torch.cat(idx).numpy()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--data_fraction", type=float, default=0.05)
    ap.add_argument("--max_train", type=int, default=None, help="cap on #train samples (smoke tests)")
    ap.add_argument("--val_size", type=int, default=4096, help="stratified validation subset for per-epoch selection")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--aug", choices=["minimal", "standard"], default="standard")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--cache", action="store_true", help="cache the selected train SUBSET in RAM")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--train_split", default="train",
                    help="ONLY for code smoke tests when train_x is not yet downloaded; results then invalid")
    ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)

    set_seed(a.seed)
    device = get_device(a.device)
    name = run_name(a.model, a.data_fraction, a.seed, a.aug, a.tag)

    tr_labels = load_labels(a.train_split)
    tr_idx = subset_indices(tr_labels, a.data_fraction, a.seed, a.max_train)
    va_labels = load_labels("valid")
    va_idx = subset_indices(va_labels, a.val_size / len(va_labels), seed=12345)  # fixed across runs
    if a.train_split == "valid":
        va_idx = np.setdiff1d(va_idx, tr_idx)
        print("[WARN] smoke test: training on VALID split. Metrics are NOT valid results.")

    train_ds = PCamDataset(a.train_split, tr_idx, get_transform(a.aug, a.seed), cache_in_memory=a.cache)
    val_ds = PCamDataset("valid", va_idx, get_transform("minimal"))
    g = torch.Generator().manual_seed(a.seed)
    train_dl = DataLoader(train_ds, batch_size=a.batch_size, shuffle=True, num_workers=a.num_workers, generator=g)
    val_dl = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=a.num_workers)
    print(f"[data] train n={len(train_ds)} (pos frac {train_ds.labels.mean():.3f}) | val n={len(val_ds)}")

    model = build_model(a.model).to(device)
    n_params = count_parameters(model)
    print(f"[model] {a.model}: {n_params:,} trainable parameters")
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    loss_fn = nn.BCEWithLogitsLoss()

    os.makedirs(os.path.join(ROOT, "checkpoints"), exist_ok=True)
    ckpt = os.path.join(ROOT, "checkpoints", f"{name}_best.pt")
    config = vars(a) | {"run_name": name, "n_train": len(train_ds), "n_val": len(val_ds), "n_params": n_params,
                        "optimizer": "Adam", "loss": "BCEWithLogitsLoss", "selection_metric": "val_auroc",
                        "env": environment_info(device)}
    history, best, bad = [], -1.0, 0
    t_start = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        pbar = tqdm(train_dl, desc=f"{name} ep{ep}", leave=False)
        for x, y, _ in pbar:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
            n += len(y)
            pbar.set_postfix(loss=f"{tot/n:.4f}")
        t_train = time.time() - t0
        yv, pv, _ = predict(model, val_dl, device)
        m = binary_metrics(yv, pv)
        vloss = float(nn.functional.binary_cross_entropy(torch.tensor(pv).clamp(1e-7, 1 - 1e-7),
                                                         torch.tensor(yv, dtype=torch.float32)))
        rec = {"epoch": ep, "train_loss": tot / n, "val_loss": vloss, "val_auroc": m["auroc"], "val_acc": m["accuracy"],
               "val_f1": m["f1"], "epoch_train_sec": t_train, "train_img_per_sec": n / t_train}
        history.append(rec)
        print(f"[ep {ep}] train_loss={rec['train_loss']:.4f} val_loss={vloss:.4f} val_auroc={m['auroc']:.4f} "
              f"val_acc={m['accuracy']:.4f} ({t_train:.0f}s, {rec['train_img_per_sec']:.0f} img/s)")
        if m["auroc"] > best:
            best, bad = m["auroc"], 0
            torch.save({"model": a.model, "state_dict": model.state_dict(), "epoch": ep, "config": config}, ckpt)
        else:
            bad += 1
            if bad >= a.patience:
                print(f"[early stop] no val AUROC improvement for {a.patience} epochs")
                break
    config["total_train_sec"] = time.time() - t_start
    config["best_val_auroc_selection_subset"] = best
    save_json({"config": config, "history": history},
              os.path.join(ROOT, "experiments", "results", f"{name}_history.json"))
    print(f"[done] best val AUROC (selection subset) = {best:.4f}; checkpoint {ckpt}")
    return ckpt


if __name__ == "__main__":
    main()
