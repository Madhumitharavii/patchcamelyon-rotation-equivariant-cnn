"""Seeding, device selection, and run-environment recording."""
import json
import os
import platform
import random
import sys

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy and PyTorch (CPU + MPS).

    NOTE: MPS kernels are not guaranteed to be bitwise deterministic, so runs on MPS are
    reproducible in sampling/initialisation but may differ slightly numerically between runs.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device(prefer: str = "auto") -> torch.device:
    """MPS if available (and not overridden), else CPU. Prints the choice."""
    if prefer == "cpu":
        dev = torch.device("cpu")
    elif torch.backends.mps.is_available():
        dev = torch.device("mps")
    else:
        dev = torch.device("cpu")
    # Ops not implemented on MPS fall back to CPU instead of raising.
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    print(f"[device] using {dev}")
    return dev


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def environment_info(device: torch.device, **extra) -> dict:
    info = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "device": str(device),
        "mps_available": bool(torch.backends.mps.is_available()),
        "deterministic_note": "MPS kernels are not guaranteed bitwise deterministic; seeds fix sampling and init.",
    }
    info.update(extra)
    return info


def save_json(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)
