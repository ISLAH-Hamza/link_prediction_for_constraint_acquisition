"""
Merge all the results into results/all_results.csv and results/all_results.json.gz, and check them.
Usage: python -m mlquacq export [results_dir]
"""
import collections
import glob
import gzip
import json
import os
import sys

import pandas as pd

from mlquacq.experiments.plan import make_plan


def load_dir(pattern):
    rows = []
    for p in glob.glob(pattern):
        with open(p) as f:
            rows.append(json.load(f))
    return rows


def main(out_dir):
    rows = load_dir(os.path.join(out_dir, "*.json"))
    errs = load_dir(os.path.join(out_dir, "_errors", "*.json"))
    machines = {}
    for p in glob.glob(os.path.join(out_dir, "_machine_*.txt")):
        with open(p) as f:
            machines[os.path.basename(p)] = f.read()
    with gzip.open(os.path.join(out_dir, "all_results.json.gz"), "wt") as f:
        json.dump(dict(results=rows, errors=errs, machines=machines), f)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "all_results.csv"), index=False)

    plan = make_plan()
    done = {r["key"] for r in rows}
    missing = [c["key"] for c in plan if c["key"] not in done]
    cpus = collections.Counter(r.get("cpu", "?") for r in rows)
    not_conv = [r["key"] for r in rows if not r.get("converged", False)]
    print(f"{len(rows)} results out of {len(plan)} planned, {len(errs)} error(s)")
    print("not converged:", len(not_conv))
    print("CPU models:", dict(cpus))
    print("runs per benchmark:", dict(collections.Counter(r["bench"] for r in rows)))
    if missing:
        print(f"{len(missing)} runs still missing: wait for the running jobs, or relaunch the campaign")
    if len(cpus) > 1:
        print("WARNING: more than one CPU model; the query counts may not be comparable")
    ok = not missing and not errs and len(cpus) == 1 and not not_conv
    print("ALL GOOD" if ok else "Not complete yet: see the messages above")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results")
