"""
Run the share of the plan given to one Slurm array task (one task = one whole node).

The plan is split between the tasks deterministically (longest runs first, each to the least loaded task), so every
task computes the same split from the plan alone. Runs already in the results directory are skipped, and so are
runs that hit the timeout in an earlier launch (unless --retry-timeouts).
Before its share, each task runs a quick test (Random, seed 0, blocks main and growacq) and stops if it fails.

Examples:
  python -m mlquacq run-slice --task 0 --ntasks 4 --out results
  python -m mlquacq run-slice --test-only --out results_test
  python -m mlquacq run-slice --benches random --seeds 0,1 --blocks main --out /tmp/out
"""
import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import warnings

from mlquacq.experiments.launch import package_root, pending, run_plan
from mlquacq.experiments.plan import MAIN_BENCHES, make_plan


def share(plan, task, n_tasks):
    loads, parts = [0.0] * n_tasks, [[] for _ in range(n_tasks)]
    for c in sorted(plan, key=lambda c: (-c["cost"], c["key"])):
        i = min(range(n_tasks), key=lambda j: loads[j])
        parts[i].append(c)
        loads[i] += c["cost"]
    return parts[task]


def physical_cores():
    """
    Physical cores given to this task, without hyperthreads: PQ-Gen has a time budget per query, so two runs on the
    two threads of one core would change the number of queries.
    """
    allowed = os.sched_getaffinity(0)
    try:
        cores, cur = set(), {}
        with open("/proc/cpuinfo") as f:
            lines = list(f) + [""]
        for line in lines:
            if not line.strip():
                if cur.get("processor") is not None and int(cur["processor"]) in allowed:
                    cores.add((cur.get("physical id"), cur.get("core id")))
                cur = {}
                continue
            k, _, v = line.partition(":")
            cur[k.strip()] = v.strip()
        return len(cores) or len(allowed)
    except Exception:
        return len(allowed)


def machine_description():
    txt = subprocess.run("hostname; lscpu | grep -E 'Model name|^CPU\\(s\\)|Thread|Core|Socket'; free -g | head -2",
                         shell=True, capture_output=True, text=True).stdout
    import cpmpy
    import networkx
    import pycona
    import sklearn
    versions = dict(python=platform.python_version(), pycona=pycona.__version__, cpmpy=cpmpy.__version__,
                    sklearn=sklearn.__version__, networkx=networkx.__version__)
    try:
        import torch
        import torch_geometric
        versions.update(torch=torch.__version__, torch_geometric=torch_geometric.__version__)
    except ImportError:
        versions.update(torch="missing")
    return txt + json.dumps(versions) + "\n"


def quick_test(out_dir, n_workers, pkg_dir, timeout):
    """ The 15 runs of Random, seed 0, in the three frameworks; True if all exist and converged. """
    test_dir = os.path.join(out_dir, "_test", os.uname().nodename)
    shutil.rmtree(test_dir, ignore_errors=True)
    plan = make_plan(benches=("random",), seeds=(0,), blocks=("main", "growacq"))
    run_plan(plan, test_dir, min(n_workers, len(plan)), pkg_dir, timeout)
    rows = []
    for c in plan:
        path = os.path.join(test_dir, c["key"] + ".json")
        if os.path.exists(path):
            with open(path) as f:
                rows.append(json.load(f))
    ok = len(rows) == len(plan) and all(r.get("converged") for r in rows)
    print(f"quick test: {len(rows)}/{len(plan)} runs, {'PASSED' if ok else 'FAILED'}", flush=True)
    return ok


def parse_args(argv):
    p = argparse.ArgumentParser(prog="python -m mlquacq run-slice", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    p.add_argument("--ntasks", type=int, default=None, help="number of array tasks (default: from Slurm, else 1)")
    p.add_argument("--out", default="results")
    p.add_argument("--workers", type=int, default=None, help="runs in parallel (default: all physical cores)")
    p.add_argument("--timeout", type=float, default=6 * 3600, help="seconds per run")
    p.add_argument("--benches", default=None, help="comma-separated subset of benchmarks (for trials)")
    p.add_argument("--seeds", default=None, help="comma-separated seeds, for every benchmark (for trials)")
    p.add_argument("--blocks", default=None, help="comma-separated subset of blocks (main, growacq, alpha, ...)")
    p.add_argument("--test-only", action="store_true", help="run the quick test and stop")
    p.add_argument("--skip-test", action="store_true", help="do not run the quick test")
    p.add_argument("--retry-timeouts", action="store_true",
                   help="run again the runs that hit --timeout in an earlier launch (default: they are skipped)")
    return p.parse_args(argv)


def n_tasks_from_slurm():
    lo, hi = os.environ.get("SLURM_ARRAY_TASK_MIN"), os.environ.get("SLURM_ARRAY_TASK_MAX")
    return int(hi) - int(lo) + 1 if lo is not None and hi is not None else 1


def main(argv):
    warnings.filterwarnings("ignore")
    args = parse_args(argv)
    pkg_dir = package_root()
    out_dir = os.path.abspath(args.out)
    n_tasks = args.ntasks if args.ntasks is not None else n_tasks_from_slurm()
    os.makedirs(out_dir, exist_ok=True)

    cores = physical_cores()
    n_workers = args.workers if args.workers is not None else cores
    info = machine_description()
    with open(os.path.join(out_dir, f"_machine_{os.uname().nodename}.txt"), "w") as f:
        f.write(info)
    print(info, flush=True)
    print(f"{cores} physical cores -> {n_workers} runs in parallel", flush=True)
    if n_workers > cores:
        print(f"WARNING: {n_workers} runs on {cores} physical cores: some runs share a core (hyperthreads), "
              "which can change the number of queries (PQ-Gen has a time budget per query)", flush=True)

    if not args.skip_test:
        if not quick_test(out_dir, n_workers, pkg_dir, args.timeout):
            sys.exit("quick test failed: nothing launched (see the _test and _errors directories)")
        if args.test_only:
            return

    kwargs = {}
    if args.benches:
        kwargs["benches"] = tuple(args.benches.split(","))
    if args.seeds:
        kwargs["seeds"] = tuple(int(s) for s in args.seeds.split(","))
        kwargs["seeds_by_bench"] = {}
    if args.blocks:
        kwargs["blocks"] = tuple(args.blocks.split(","))
    plan = make_plan(**kwargs)
    mine = share(plan, args.task, n_tasks)
    print(f"task {args.task}/{n_tasks}: {len(mine)} runs in its share, "
          f"{len(pending(mine, out_dir, args.retry_timeouts))} still to run", flush=True)
    run_plan(mine, out_dir, n_workers, pkg_dir, args.timeout, retry_timeouts=args.retry_timeouts)


if __name__ == "__main__":
    main(sys.argv[1:])
