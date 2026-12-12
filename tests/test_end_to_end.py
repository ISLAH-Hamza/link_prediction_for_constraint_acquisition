"""
Full acquisition runs on Random (seed 0): every method learns a network equivalent to the target.
These are the runs of the quick test of the campaign. Skip them with: pytest -m "not slow"
"""
import json
import os

import pytest

from mlquacq.experiments.launch import package_root, run_plan
from mlquacq.experiments.plan import make_config, make_plan
from mlquacq.experiments.run_one import execute


@pytest.mark.slow
@pytest.mark.parametrize("method", ["quacq", "mquacq2", "pquacq", "mlp", "gin"])
def test_method_converges_in_quacq(method):
    row = execute(make_config("random", method, 0), solver_workers=1)
    assert row["status"] == "ok" and row["converged"]
    assert row["total"] == row["membership"] + row["recommendation"]
    assert row["rec_yes"] + row["rec_no"] == row["recommendation"]
    if method in ("mlp", "gin"):
        assert "st_n_qa" in row and "st_rec_model" in row


@pytest.mark.slow
@pytest.mark.parametrize("framework", ["growacq_plain", "growacq_guided"])
def test_mlp_converges_in_growacq(framework):
    row = execute(make_config("random", "mlp", 0, framework=framework), solver_workers=1)
    assert row["status"] == "ok" and row["converged"]


@pytest.mark.slow
def test_run_plan_writes_results_and_resumes(results_dir):
    plan = [c for c in make_plan(benches=("random",), seeds=(0,), blocks=("main",)) if c["method"] in ("quacq", "mlp")]
    assert run_plan(plan, str(results_dir), 2, package_root(), timeout=1800, log_every=1) == []
    for c in plan:
        with open(os.path.join(results_dir, c["key"] + ".json")) as f:
            row = json.load(f)
        assert row["key"] == c["key"] and row["converged"] and "cost" not in row
    assert run_plan(plan, str(results_dir), 2, package_root(), timeout=1800) == []   # nothing left to run
