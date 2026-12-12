"""Strict oracle and PyConA patches."""
import cpmpy as cp
import pycona.active_algorithms.mquacq2 as mquacq2_module
import pycona.query_generation.pqgen as pqgen_module
from cpmpy.solvers.ortools import CPM_ortools
from pycona.answering_queries.constraint_oracle import ConstraintOracle

from mlquacq.oracle import StrictOracle
from mlquacq.patches import _mquacq2_find_neighbours, apply_patches


def _network():
    x = cp.intvar(0, 5, shape=3, name="v")
    return x, [x[0] < x[1], x[1] < x[2]]


def test_strict_oracle_accepts_target_and_its_rewriting():
    x, target = _network()
    oracle = StrictOracle(target)
    assert oracle.answer_recommendation_query(x[0] < x[1])
    assert oracle.answer_recommendation_query(x[1] > x[0])   # same constraint, other writing


def test_strict_oracle_refuses_implied_constraint():
    x, target = _network()
    implied = x[0] < x[2]
    assert ConstraintOracle(target).answer_recommendation_query(implied)   # pycona says yes
    assert not StrictOracle(target).answer_recommendation_query(implied)   # not in the target network


def test_strict_oracle_refuses_unrelated_constraint():
    x, target = _network()
    assert not StrictOracle(target).answer_recommendation_query(x[0] != x[1])


def test_apply_patches_is_idempotent():
    apply_patches(1)
    original_solve = CPM_ortools._original_solve
    original_generate = pqgen_module.PQGen._original_generate
    apply_patches(3)
    assert CPM_ortools._original_solve is original_solve
    assert pqgen_module.PQGen._original_generate is original_generate
    assert CPM_ortools.solve is not original_solve
    assert mquacq2_module.MQuAcq2.find_neighbours is _mquacq2_find_neighbours


def test_patched_solve_forces_num_workers():
    seen = {}

    def fake_solve(self, time_limit=None, *args, **kwargs):
        seen.update(kwargs)
        return True

    apply_patches(1)
    saved = CPM_ortools._original_solve
    try:
        CPM_ortools._original_solve = fake_solve
        apply_patches(4)
        x = cp.intvar(0, 3, shape=2, name="w")
        CPM_ortools(cp.Model([x[0] != x[1]])).solve(num_workers=8)
        assert seen["num_workers"] == 4
    finally:
        CPM_ortools._original_solve = saved
        apply_patches(1)
