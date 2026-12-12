"""Where is the campaign? Usage: python -m mlquacq progress [results_dir]"""
import glob
import os
import sys

from mlquacq.experiments.launch import timed_out
from mlquacq.experiments.plan import make_plan


def main(out_dir):
    plan = make_plan()
    done = {os.path.basename(p)[:-5] for p in glob.glob(os.path.join(out_dir, "*.json"))}
    n_done = sum(c["key"] in done for c in plan)
    cost = sum(c["cost"] for c in plan)
    cost_done = sum(c["cost"] for c in plan if c["key"] in done)
    err_keys = [os.path.basename(p)[:-5] for p in glob.glob(os.path.join(out_dir, "_errors", "*.json"))]
    n_timeout = sum(timed_out(out_dir, k) for k in err_keys)
    print(f"{n_done} / {len(plan)} runs done ({100 * cost_done / cost:.0f}% of the compute); "
          f"{len(err_keys) - n_timeout} error(s), retried at the next launch; "
          f"{n_timeout} timeout(s), retried only with --retry-timeouts")
    by_block = {}
    for c in plan:
        for b in c["blocks"]:
            d, t = by_block.get(b, (0, 0))
            by_block[b] = (d + (c["key"] in done), t + 1)
    for b, (d, t) in sorted(by_block.items()):
        print(f"  {b:9s} {d:6d} / {t}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results")
