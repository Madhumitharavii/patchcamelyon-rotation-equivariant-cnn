"""Aggregate *_eval-valid_metrics.json over seeds: mean, sample std, and per-seed values.

Writes experiments/results/aggregate_valid.csv. Groups by (model, data_fraction, aug).
"""
import glob
import json
import os

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(ROOT, "experiments", "results")
KEYS = ["accuracy", "precision", "recall_sensitivity", "specificity", "f1", "auroc", "auprc"]


def main():
    rows = []
    for f in glob.glob(os.path.join(RES, "*_eval-valid_metrics.json")):
        d = json.load(open(f))
        c = d["train_config"]
        hist = json.load(open(os.path.join(RES, d["run_name"] + "_history.json")))
        r = {"model": c["model"], "data_fraction": c["data_fraction"], "aug": c["aug"], "seed": c["seed"],
             "n_train": c["n_train"], "best_epoch": d["checkpoint_epoch"], "epochs_run": len(hist["history"]),
             "train_sec": round(hist["config"]["total_train_sec"]),
             "slide_proxy_auroc": (d["slide_proxy_max_prob_metrics"] or {}).get("auroc")}
        r.update({k: d["patch_metrics"][k] for k in KEYS})
        rows.append(r)
    df = pd.DataFrame(rows).sort_values(["data_fraction", "aug", "model", "seed"])
    df.to_csv(os.path.join(RES, "per_run_valid.csv"), index=False)
    g = df.groupby(["data_fraction", "aug", "model"])
    agg = g[KEYS + ["slide_proxy_auroc"]].agg(["mean", "std"]).round(4)
    agg.insert(0, ("n_seeds", ""), g.size())
    agg.to_csv(os.path.join(RES, "aggregate_valid.csv"))
    pd.set_option("display.width", 250)
    print(df.to_string(index=False))
    print()
    print(agg.to_string())


if __name__ == "__main__":
    main()
