"""Resume logic, atomic writes, error files, Slurm share, command line."""
import json
import os
import subprocess
import sys

import pytest

from mlquacq.experiments import run_one
from mlquacq.experiments.launch import package_root, pending, single_core_env, timed_out
from mlquacq.experiments.plan import make_config, make_plan
from mlquacq.experiments.run_slice import n_tasks_from_slurm, parse_args, share


def _write(path, row):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(row, f)


def test_pending_skips_done_and_timed_out_runs(results_dir):
    plan = [make_config("random", m, 0) for m in ("quacq", "mlp", "gin", "pquacq")]
    done, timeout, error, todo = plan
    _write(os.path.join(results_dir, done["key"] + ".json"), {"status": "ok"})
    _write(os.path.join(results_dir, "_errors", timeout["key"] + ".json"), {"status": "timeout"})
    _write(os.path.join(results_dir, "_errors", error["key"] + ".json"), {"status": "error"})
    assert timed_out(str(results_dir), timeout["key"]) and not timed_out(str(results_dir), error["key"])
    assert [c["key"] for c in pending(plan, str(results_dir))] == [error["key"], todo["key"]]
    assert [c["key"] for c in pending(plan, str(results_dir), retry_timeouts=True)] == \
        [timeout["key"], error["key"], todo["key"]]


def test_timed_out_with_unreadable_file(results_dir):
    path = os.path.join(results_dir, "_errors", "k.json")
    os.makedirs(os.path.dirname(path))
    with open(path, "w") as f:
        f.write("{not json")
    assert not timed_out(str(results_dir), "k")


def test_write_json_is_atomic(tmp_path):
    path = str(tmp_path / "a" / "b.json")
    run_one.write_json(path, {"x": 1})
    with open(path) as f:
        assert json.load(f) == {"x": 1}
    assert not os.path.exists(path + ".tmp")


def test_run_one_skips_an_existing_result(results_dir):
    cfg = make_config("random", "quacq", 0)
    path = os.path.join(results_dir, cfg["key"] + ".json")
    _write(path, {"status": "ok", "marker": True})
    run_one.main(cfg, str(results_dir), 1)
    with open(path) as f:
        assert json.load(f)["marker"]


def test_run_one_records_an_error(results_dir):
    cfg = dict(make_config("random", "quacq", 0), bench="nope")
    run_one.main(cfg, str(results_dir), 1)
    with open(os.path.join(results_dir, "_errors", cfg["key"] + ".json")) as f:
        row = json.load(f)
    assert row["status"] == "error" and "KeyError" in row["error"]
    assert not os.path.exists(os.path.join(results_dir, cfg["key"] + ".json"))


def test_share_is_a_deterministic_partition():
    plan = make_plan(benches=("random", "zebra"), seeds=(0, 1))
    parts = [share(plan, t, 4) for t in range(4)]
    keys = [c["key"] for p in parts for c in p]
    assert sorted(keys) == sorted(c["key"] for c in plan)
    assert [c["key"] for c in share(plan, 2, 4)] == [c["key"] for c in parts[2]]
    loads = [sum(c["cost"] for c in p) for p in parts]
    assert max(loads) - min(loads) <= max(c["cost"] for c in plan)


def test_n_tasks_from_slurm(monkeypatch):
    monkeypatch.delenv("SLURM_ARRAY_TASK_MIN", raising=False)
    monkeypatch.delenv("SLURM_ARRAY_TASK_MAX", raising=False)
    assert n_tasks_from_slurm() == 1
    monkeypatch.setenv("SLURM_ARRAY_TASK_MIN", "0")
    monkeypatch.setenv("SLURM_ARRAY_TASK_MAX", "15")
    assert n_tasks_from_slurm() == 16


def test_parse_args_defaults(monkeypatch):
    monkeypatch.delenv("SLURM_ARRAY_TASK_ID", raising=False)
    args = parse_args([])
    assert (args.task, args.ntasks, args.out, args.timeout) == (0, None, "results", 6 * 3600)
    assert not args.test_only and not args.skip_test and not args.retry_timeouts


def test_package_root_contains_the_package():
    assert os.path.isfile(os.path.join(package_root(), "mlquacq", "experiments", "run_one.py"))


def test_single_core_env():
    env = single_core_env("/some/dir", 1)
    assert env["OMP_NUM_THREADS"] == "1" and env["CUDA_VISIBLE_DEVICES"] == ""
    assert env["PYTHONPATH"].startswith("/some/dir" + os.pathsep)


def test_cli_help_and_unknown_command():
    out = subprocess.run([sys.executable, "-m", "mlquacq"], capture_output=True, text=True)
    assert out.returncode == 0 and "run-slice" in out.stdout
    out = subprocess.run([sys.executable, "-m", "mlquacq", "nope"], capture_output=True, text=True)
    assert out.returncode != 0 and "unknown command" in out.stderr


def test_run_one_module_is_runnable(results_dir):
    # the module path launch.py uses for its subprocesses
    cfg = dict(make_config("random", "quacq", 0), bench="nope")
    subprocess.run([sys.executable, "-m", "mlquacq.experiments.run_one", json.dumps(cfg), str(results_dir), "1"],
                   check=True, capture_output=True)
    assert os.path.exists(os.path.join(results_dir, "_errors", cfg["key"] + ".json"))
