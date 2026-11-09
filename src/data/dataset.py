"""Lazy HDF5 PyTorch Dataset for PatchCamelyon.

- Images (x: N x 96 x 96 x 3 uint8) are read per-item from HDF5; the full array is never loaded.
- The HDF5 handle is opened lazily *inside* the worker process (h5py handles are not fork-safe).
- Labels (tiny) are loaded eagerly. Metadata CSV (incl. `wsi` slide id) is attached if present.
- `subset_indices` gives reproducible, class-stratified sampling for data-fraction experiments.
"""
import os

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

RAW = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw"))
SPLITS = ("train", "valid", "test")


def paths(split: str, root: str = RAW) -> dict:
    assert split in SPLITS, split
    p = os.path.join(root, f"camelyonpatch_level_2_split_{split}")
    return {"x": p + "_x.h5", "y": p + "_y.h5", "meta": p + "_meta.csv"}


def load_labels(split: str, root: str = RAW) -> np.ndarray:
    with h5py.File(paths(split, root)["y"], "r") as f:
        return f["y"][:].reshape(-1).astype(np.int64)


def load_meta(split: str, root: str = RAW) -> pd.DataFrame:
    return pd.read_csv(paths(split, root)["meta"], index_col=0)


def subset_indices(labels: np.ndarray, fraction: float, seed: int = 42, max_n: int | None = None) -> np.ndarray:
    """Class-stratified random subset (sorted indices for HDF5 read locality)."""
    rng = np.random.default_rng(seed)
    if fraction >= 1.0 and max_n is None:
        return np.arange(len(labels))
    out = []
    n_total = int(round(len(labels) * min(fraction, 1.0)))
    if max_n is not None:
        n_total = min(n_total, max_n)
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        k = int(round(n_total * len(idx) / len(labels)))
        out.append(rng.choice(idx, size=k, replace=False))
    return np.sort(np.concatenate(out))


class PCamDataset(Dataset):
    def __init__(self, split: str, indices=None, transform=None, root: str = RAW, cache_in_memory: bool = False):
        self.split = split
        self.p = paths(split, root)
        self.labels_all = load_labels(split, root)
        self.indices = np.arange(len(self.labels_all)) if indices is None else np.asarray(indices)
        self.labels = self.labels_all[self.indices]
        self.transform = transform
        self._h5 = None
        self._cache = None
        if cache_in_memory:
            # Only the selected SUBSET is cached (e.g. a 5% pilot), never the full split.
            # Memory-safe load (matters at 100%: the train split is 7.25 GB):
            #  - a contiguous index range is read as one slice (h5py point selection is slow),
            #  - indices from subset_indices are already sorted, so no reorder copy is made.
            # The cached array is identical to the previous implementation's for sorted indices.
            idx = self.indices
            with h5py.File(self.p["x"], "r") as f:
                contiguous = len(idx) > 0 and idx[-1] - idx[0] + 1 == len(idx) and np.all(np.diff(idx) == 1)
                self._cache = f["x"][int(idx[0]):int(idx[-1]) + 1] if contiguous else f["x"][np.sort(idx)]
            if not np.all(np.diff(idx) > 0):
                self._cache = self._cache[np.argsort(np.argsort(idx))]

    def _x(self):
        if self._h5 is None:
            self._h5 = h5py.File(self.p["x"], "r")
        return self._h5["x"]

    def __len__(self):
        return len(self.indices)

    def get_raw(self, i):
        if self._cache is not None:
            return self._cache[i]
        return self._x()[int(self.indices[i])]

    def __getitem__(self, i):
        img = self.get_raw(i)
        x = self.transform(img) if self.transform else torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        return x, torch.tensor(self.labels[i], dtype=torch.float32), int(self.indices[i])

    def __getstate__(self):  # make picklable for DataLoader workers
        s = self.__dict__.copy()
        s["_h5"] = None
        return s
