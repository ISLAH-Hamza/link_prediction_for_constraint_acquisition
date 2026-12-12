"""
Mean number of queries per benchmark and method in the reference configuration (Tables 1 to 3 of the paper).
Usage: python -m mlquacq summary [results_dir | all_results.csv]
"""
import glob
import json
import os
import sys

import pandas as pd


def load(src):
    if src.endswith(".csv"):
        return pd.read_csv(src)
    rows = []
    for p in glob.glob(os.path.join(src, "*.json")):
        with open(p) as f:
            rows.append(json.load(f))
    return pd.DataFrame(rows)


def reference(df, framework, alpha=4, k=10, tau=0.7, num_layers=2, cost_aware=True, drop=""):
    """ Runs of the reference configuration in one framework (parameters a method does not use are NaN). """
    q = df[df.framework == framework]
    rec = q.method.isin(["pquacq", "mlp", "gin"])
    ml = q.method.isin(["mlp", "gin"])
    keep = (~rec | (q.alpha == alpha))
    keep &= ~ml | ((q.k == k) & (q.tau == tau) & (q.cost_aware.astype(str) == str(cost_aware)) &
                   (q["drop"].fillna("") == drop))
    keep &= (q.method != "gin") | (q.num_layers == num_layers)
    return q[keep]


def main(src):
    df = load(src)
    if df.empty:
        sys.exit("No result yet.")
    if "drop" not in df:
        df["drop"] = ""
    pd.set_option("display.width", 200)
    order = ["quacq", "mquacq2", "pquacq", "mlp", "gin"]
    titles = (("quacq", "Without GrowAcq (Table 1)"), ("growacq_plain", "GrowAcq without guidance (Table 2)"),
              ("growacq_guided", "GrowAcq with guidance (Table 3)"))
    for fw, title in titles:
        q = reference(df, fw)
        if q.empty:
            continue
        t = q.groupby(["bench", "method"]).total.mean().unstack().round(1)
        t = t[[m for m in order if m in t.columns]]
        seeds = q.groupby("bench").seed.nunique().rename("seeds")
        print(f"\n{title}: mean number of queries\n" + pd.concat([t, seeds], axis=1).to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results")
