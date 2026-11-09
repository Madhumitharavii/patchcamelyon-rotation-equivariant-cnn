"""Tensor transforms for PCam patches (uint8 HWC numpy -> float CHW tensor).

Augmentation configs:
  minimal : scale to [0,1] + per-channel normalisation (no resize needed: patches are already 96x96)
  standard: minimal + random horizontal flip + random vertical flip + random 90-degree rotation

Synthetic perturbations (brightness, hue) are provided for LATER robustness tests. They are
synthetic stress tests, NOT external validation on data from another centre/scanner.
"""
import numpy as np
import torch

# Normalisation constants: fixed at 0.5/0.5 (not estimated from data) so that no statistic is
# computed from validation/test data. Replace with training-set statistics in the full study.
MEAN = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
STD = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)


def to_tensor(img: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div_(255.0)


def normalize(x: torch.Tensor) -> torch.Tensor:
    return (x - MEAN) / STD


class MinimalTransform:
    name = "minimal"

    def __call__(self, img, rng=None):
        return normalize(to_tensor(img))


class StandardTransform:
    """Random h-flip, v-flip and k*90-degree rotation (together: the dihedral group D4)."""

    name = "standard"

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)

    def __call__(self, img, rng=None):
        rng = rng or self.rng
        x = to_tensor(img)
        if rng.random() < 0.5:
            x = torch.flip(x, dims=[2])
        if rng.random() < 0.5:
            x = torch.flip(x, dims=[1])
        k = int(rng.integers(0, 4))
        if k:
            x = torch.rot90(x, k, dims=(1, 2))
        return normalize(x)


def get_transform(name: str, seed: int = 42):
    if name == "minimal":
        return MinimalTransform()
    if name == "standard":
        return StandardTransform(seed)
    raise ValueError(f"unknown augmentation config: {name}")


# ---------------- synthetic perturbations (for later robustness experiments) ----------------

def perturb_brightness(x01: torch.Tensor, delta: float) -> torch.Tensor:
    """Additive brightness shift on a [0,1] CHW tensor, clipped to [0,1]."""
    return (x01 + delta).clamp_(0.0, 1.0)


def perturb_hue(x01: torch.Tensor, shift: float) -> torch.Tensor:
    """Mild hue rotation (shift in [-0.5, 0.5] of the hue circle) on a [0,1] CHW tensor."""
    from skimage.color import hsv2rgb, rgb2hsv

    hsv = rgb2hsv(x01.permute(1, 2, 0).numpy())
    hsv[..., 0] = (hsv[..., 0] + shift) % 1.0
    return torch.from_numpy(hsv2rgb(hsv)).permute(2, 0, 1).float()
