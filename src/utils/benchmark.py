"""MPS vs CPU training-step throughput for both models (synthetic input, batch sizes 16/32)."""
import time

import torch
import torch.nn as nn

from src.models.baseline_cnn import BaselineCNN
from src.models.rotation_equivariant import P4CNN
from src.utils.reproducibility import save_json


def bench(model_cls, device, bs, steps=20, warmup=5):
    torch.manual_seed(0)
    m = model_cls().to(device)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    x = torch.randn(bs, 3, 96, 96, device=device)
    y = torch.randint(0, 2, (bs,), device=device).float()
    lf = nn.BCEWithLogitsLoss()
    for i in range(warmup + steps):
        if i == warmup:
            if device.type == "mps":
                torch.mps.synchronize()
            t0 = time.time()
        opt.zero_grad()
        lf(m(x), y).backward()
        opt.step()
    if device.type == "mps":
        torch.mps.synchronize()
    return bs * steps / (time.time() - t0)


if __name__ == "__main__":
    res = []
    devs = [torch.device("cpu")] + ([torch.device("mps")] if torch.backends.mps.is_available() else [])
    for name, cls in (("baseline", BaselineCNN), ("p4", P4CNN)):
        for dev in devs:
            for bs in (16, 32):
                r = bench(cls, dev, bs, steps=10 if dev.type == "cpu" else 30)
                res.append({"model": name, "device": str(dev), "batch_size": bs, "train_img_per_sec": round(r, 1)})
                print(res[-1])
    save_json(res, "experiments/results/mps_benchmark.json")
