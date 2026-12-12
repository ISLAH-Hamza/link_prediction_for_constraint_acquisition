"""Benchmarks: sizes, satisfiability, determinism."""
import cpmpy as cp
import pytest

from mlquacq.benchmarks import make_benchmark


@pytest.mark.parametrize("name, n_vars, n_target, n_language", [
    ("zebra", 25, 61, 9),
    ("murder", 20, 52, 6),
    ("rlfap", 25, 125, 11),
    ("rlfap_large", 50, 325, 11),
    ("jigsaw6", 36, 217, 4),
    ("random", 20, 44, 6),
    ("phased_small", 20, 115, 8),
    ("phased_large", 48, 488, 8),
])
def test_benchmark_sizes(name, n_vars, n_target, n_language):
    instance, oracle = make_benchmark(name, 0)
    assert len(list(instance.variables.flatten())) == n_vars
    assert len(oracle.constraints) == n_target
    assert len(instance.language) == n_language


@pytest.mark.parametrize("name", ["rlfap", "jigsaw6", "random", "phased_small"])
def test_target_network_is_satisfiable(name):
    _, oracle = make_benchmark(name, 0)
    assert cp.Model(list(oracle.constraints)).solve()


def test_random_depends_on_seed_only():
    def target(seed):
        return sorted(str(c) for c in make_benchmark("random", seed)[1].constraints)
    assert target(0) == target(0)
    assert target(0) != target(1)


def test_other_benchmarks_ignore_seed():
    def target(seed):
        return sorted(str(c) for c in make_benchmark("rlfap", seed)[1].constraints)
    assert target(0) == target(7)


def test_zebra_starts_with_known_clues():
    instance, _ = make_benchmark("zebra", 0)
    assert len(instance.cl) == 2


def test_unknown_benchmark():
    with pytest.raises(KeyError):
        make_benchmark("nope", 0)
