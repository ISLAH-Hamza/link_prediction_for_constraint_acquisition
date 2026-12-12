"""
Parallel launch with resume: every configuration is a subprocess `python -m mlquacq.experiments.run_one`, which writes
out_dir/<key>.json. Configurations whose result file exists are skipped. One subprocess = one run = one core.
"""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed


def package_root():
    """ Directory that contains the mlquacq package (the pkg_dir of run_plan): src/ in this repository. """
    import mlquacq
    return os.path.dirname(os.path.dirname(os.path.abspath(mlquacq.__file__)))


def timed_out(out_dir, key):
    """ True if the run already hit the per-run timeout in an earlier launch. """
    path = os.path.join(out_dir, "_errors", key + ".json")
    if not os.path.exists(path):
        return False
    try:
        with open(path) as f:
            return json.load(f).get("status") == "timeout"
    except (OSError, ValueError):
        return False


def pending(plan, out_dir, retry_timeouts=False):
    """
    The runs of plan that still have to be executed.

    :param plan: list of configurations.
    :param out_dir: results directory; a run is done when out_dir/<key>.json exists.
    :param retry_timeouts: False: a run that hit the timeout in an earlier launch is not run again.
    :return: list of configurations. Runs that crashed with an error are always retried.
    """
    return [c for c in plan if not os.path.exists(os.path.join(out_dir, c["key"] + ".json"))
            and (retry_timeouts or not timed_out(out_dir, c["key"]))]


def single_core_env(pkg_dir, solver_workers):
    """ Environment of a run: one thread for every numerical library, CPU only. """
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", CUDA_VISIBLE_DEVICES="", PYTHONWARNINGS="ignore",
               CP_WORKERS=str(solver_workers))
    env["PYTHONPATH"] = pkg_dir + os.pathsep + env.get("PYTHONPATH", "")
    return env


def run_one_subprocess(cfg, out_dir, env, pkg_dir, timeout, solver_workers):
    """ Run one configuration in its own process; return (key, status). """
    job = {k: v for k, v in cfg.items() if k != "cost"}
    try:
        subprocess.run([sys.executable, "-m", "mlquacq.experiments.run_one", json.dumps(job), out_dir, str(solver_workers)],
                       env=env, cwd=pkg_dir, timeout=timeout, capture_output=True)
    except subprocess.TimeoutExpired:
        path = os.path.join(out_dir, "_errors", cfg["key"] + ".json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(dict(job, status="timeout", timeout=timeout), f)
        return cfg["key"], "timeout"
    ok = os.path.exists(os.path.join(out_dir, cfg["key"] + ".json"))
    return cfg["key"], "ok" if ok else "error"


def run_plan(plan, out_dir, n_workers, pkg_dir, timeout, solver_workers=1, log_every=50, retry_timeouts=False):
    """
    Run every pending configuration of plan, n_workers at a time, longest first.

    :param plan: list of configurations (plan.make_plan).
    :param out_dir: results directory.
    :param n_workers: number of runs in parallel (one core each).
    :param pkg_dir: directory that contains the mlquacq package (src/ in this repository, see package_root).
    :param timeout: seconds after which a run is stopped and recorded as an error.
    :param solver_workers: OR-Tools workers per solver call.
    :param log_every: print a progress line every log_every finished runs.
    :param retry_timeouts: also run again the runs that hit the timeout in an earlier launch.
    :return: list of (key, status) for the runs that did not succeed.
    """
    os.makedirs(out_dir, exist_ok=True)
    todo = sorted(pending(plan, out_dir, retry_timeouts), key=lambda c: -c.get("cost", 1.0))
    n_done = sum(os.path.exists(os.path.join(out_dir, c["key"] + ".json")) for c in plan)
    print(f"{len(plan)} runs in this share, {n_done} already done, {len(plan) - n_done - len(todo)} skipped "
          f"(timed out before), {len(todo)} to run on {n_workers} cores", flush=True)
    if not todo:
        return []
    env = single_core_env(pkg_dir, solver_workers)
    bad = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futures = [pool.submit(run_one_subprocess, c, out_dir, env, pkg_dir, timeout, solver_workers) for c in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            key, status = fut.result()
            if status != "ok":
                bad.append((key, status))
                print(f"  {status}: {key}", flush=True)
            if i % log_every == 0 or i == len(todo):
                print(f"[{i}/{len(todo)}] {(time.time() - t0) / 3600:.2f} h, {len(bad)} failure(s)", flush=True)
    print(f"finished in {(time.time() - t0) / 3600:.2f} h; {len(bad)} failure(s)", flush=True)
    return bad
