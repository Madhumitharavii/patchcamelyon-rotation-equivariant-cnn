"""Audit the actual PCam files on disk. Writes experiments/results/dataset_audit.txt.

Reports file names/sizes, HDF5 keys/shapes/dtypes/storage layout, class balance, metadata
columns, unique slide (wsi) counts, slide overlap between splits, label vs metadata agreement.
Nothing is assumed: missing files are reported as missing.
"""
import io
import os
import sys
from contextlib import redirect_stdout

import h5py
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "experiments", "results", "dataset_audit.txt")
SPLITS = ("train", "valid", "test")


def audit():
    print("PCam DATASET AUDIT")
    print("Source: Zenodo record 2546921 (https://zenodo.org/records/2546921), "
          "docs https://github.com/basveeling/pcam")
    print("\n== Files in data/raw ==")
    for f in sorted(os.listdir(RAW)):
        p = os.path.join(RAW, f)
        if os.path.isfile(p):
            print(f"  {f:55s} {os.path.getsize(p)/1e6:12.2f} MB")

    labels, metas = {}, {}
    print("\n== HDF5 contents ==")
    for s in SPLITS:
        for kind in ("x", "y"):
            p = os.path.join(RAW, f"camelyonpatch_level_2_split_{s}_{kind}.h5")
            if not os.path.exists(p):
                print(f"  {s}_{kind}: MISSING (not downloaded yet)")
                continue
            with h5py.File(p, "r") as f:
                for k in f.keys():
                    d = f[k]
                    print(f"  {s}_{kind}['{k}']: shape={d.shape} dtype={d.dtype} chunks={d.chunks} "
                          f"compression={d.compression}")
                    if kind == "x":
                        sample = d[:256]
                        print(f"     first-256 pixel stats: min={sample.min()} max={sample.max()} "
                              f"mean={sample.mean():.2f}")
                    if kind == "y":
                        labels[s] = d[:].reshape(-1)
    print("\n== Labels ==")
    for s, y in labels.items():
        vals, cnt = np.unique(y, return_counts=True)
        print(f"  {s}: n={len(y)} values={dict(zip(vals.tolist(), cnt.tolist()))} "
              f"positive fraction={y.mean():.4f}")

    print("\n== Metadata CSV ==")
    for s in SPLITS:
        p = os.path.join(RAW, f"camelyonpatch_level_2_split_{s}_meta.csv")
        if not os.path.exists(p):
            print(f"  {s}: MISSING")
            continue
        m = pd.read_csv(p, index_col=0)
        metas[s] = m
        print(f"  {s}: rows={len(m)} columns={list(m.columns)} dtypes={dict(m.dtypes.astype(str))}")
        print(f"     index is 0..N-1: {bool((m.index.values == np.arange(len(m))).all())}")
        if "wsi" in m:
            print(f"     unique wsi={m['wsi'].nunique()}  wsi name prefixes="
                  f"{sorted(m['wsi'].str.rsplit('_', n=1).str[0].unique().tolist())}")
            per = m.groupby("wsi").size()
            print(f"     patches per wsi: min={per.min()} median={int(per.median())} max={per.max()}")
        if s in labels and len(labels[s]) == len(m):
            for col in ("center_tumor_patch", "tumor_patch"):
                if col in m:
                    agree = (m[col].astype(bool).values == labels[s].astype(bool)).mean()
                    print(f"     agreement(label y, meta '{col}') = {agree:.6f}")

    if all(s in metas and "wsi" in metas[s] for s in SPLITS):
        W = {s: set(metas[s]["wsi"]) for s in SPLITS}
        print("\n== Slide (wsi) overlap between splits ==")
        for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
            inter = W[a] & W[b]
            print(f"  |{a} ∩ {b}| = {len(inter)}  {sorted(inter)[:10]}")
        disjoint = all(len(W[a] & W[b]) == 0 for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")))
        print(f"  slide-disjoint according to metadata 'wsi' column: {disjoint}")

    print("\n== Label rule (verbatim from official README, github.com/basveeling/pcam) ==")
    print('  "A positive label indicates that the center 32x32px region of a patch contains at least '
          'one pixel of tumor tissue. Tumor tissue in the outer region of the patch does not influence the label."')
    print("\n== Notes ==")
    print("  * MD5s were verified against the Zenodo API checksums. The GitHub README table lists the valid/test")
    print("    x and y MD5s in swapped order relative to Zenodo; Zenodo values (computed on the files) were used.")
    print("  * The README states the meta CSV 'is not used in training for or evaluating the benchmark'.")


if __name__ == "__main__":
    buf = io.StringIO()
    with redirect_stdout(buf):
        audit()
    text = buf.getvalue()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write(text)
    sys.stdout.write(text + f"\n[saved] {OUT}\n")
