"""Benchmarks: Zebra, Murder, RLFAP, RLFAP (L), Jigsaw 6x6, Random, Phased (S), Phased (L)."""
import random

import cpmpy as cp
from cpmpy.transformations.normalize import toplevel_list
from pycona import benchmarks as pycona_benchmarks
from pycona.answering_queries.constraint_oracle import ConstraintOracle
from pycona.problem_instance import ProblemInstance, absvar


def rlfap():
    """ 25 links, 5 stations: != inside a station, |x-y| > 2 between neighbouring stations. Language: =, !=, |x-y| > p (p=1..9). """
    x = cp.intvar(0, 32, shape=25, name="x")
    v = list(x)
    groups = [v[i:i + 5] for i in range(0, 25, 5)]
    C = [g[i] != g[j] for g in groups for i in range(5) for j in range(i + 1, 5)]
    for a, b in [(0, 1), (1, 2), (3, 4)]:
        C += [cp.abs(v1 - v2) > 2 for v1 in groups[a] for v2 in groups[b]]
    AV = absvar(2)
    language = [AV[0] == AV[1], AV[0] != AV[1]] + [cp.abs(AV[0] - AV[1]) > p for p in range(1, 10)]
    return ProblemInstance(variables=x, language=language, name="rlfap"), ConstraintOracle(list(set(toplevel_list(C))))


def rlfap_large(n_stations=10, links=5, sep=2):
    """ RLFAP, large instance: 10 stations of 5 links (50 variables), consecutive stations are neighbours. """
    x = cp.intvar(0, 32, shape=n_stations * links, name="x")
    v = list(x)
    groups = [v[i:i + links] for i in range(0, n_stations * links, links)]
    C = [g[i] != g[j] for g in groups for i in range(links) for j in range(i + 1, links)]
    for a in range(n_stations - 1):
        C += [cp.abs(v1 - v2) > sep for v1 in groups[a] for v2 in groups[a + 1]]
    AV = absvar(2)
    language = [AV[0] == AV[1], AV[0] != AV[1]] + [cp.abs(AV[0] - AV[1]) > p for p in range(1, 10)]
    assert cp.Model(C).solve()
    x.clear()
    return (ProblemInstance(variables=x, language=language, name="rlfap_large"),
            ConstraintOracle(list(set(toplevel_list(C)))))


def jigsaw6():
    """ Jigsaw Sudoku 6x6 of the paper (217 != constraints). Language: =, !=, >=, <=. """
    x = cp.intvar(1, 6, shape=36, name="x")
    v = list(x)
    pairs = [(0, 13), (6, 13), (18, 13), (24, 13), (1, 8), (1, 14), (1, 15), (2, 7), (2, 15), (7, 14), (7, 15),
             (8, 15), (3, 10), (3, 11), (4, 9), (4, 11), (5, 9), (5, 10), (16, 19), (16, 20), (16, 21), (16, 26),
             (19, 26), (21, 26), (22, 26), (17, 28), (17, 34), (23, 28), (23, 34), (29, 34), (28, 35), (25, 30),
             (25, 32), (25, 33), (27, 30), (27, 31), (27, 32)]
    C = [v[a] != v[b] for a, b in pairs]
    for k in range(6):
        for idx in ([6 * k + c for c in range(6)], [6 * r + k for r in range(6)]):
            C += [v[i] != v[j] for t, i in enumerate(idx) for j in idx[t + 1:]]
    AV = absvar(2)
    language = [AV[0] == AV[1], AV[0] != AV[1], AV[0] >= AV[1], AV[0] <= AV[1]]
    return ProblemInstance(variables=x, language=language, name="jigsaw6"), ConstraintOracle(list(set(toplevel_list(C))))


def random_csp(seed=0, n=20, dom=20, density=0.4):
    """ Random binary network with a planted solution (generator of the paper); one instance per seed. """
    rng = random.Random(seed)
    x = cp.intvar(0, dom, shape=n, name="x")
    v = list(x)
    sol = [rng.randint(0, dom) for _ in range(n)]
    ops = {"==": (lambda a, b: a == b), "!=": (lambda a, b: a != b), ">": (lambda a, b: a > b),
           "<": (lambda a, b: a < b), ">=": (lambda a, b: a >= b), "<=": (lambda a, b: a <= b)}
    C = []
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < density:
                op = rng.choice(list(ops))
                if ops[op](sol[i], sol[j]):
                    C.append(ops[op](v[i], v[j]))   # the same lambdas build the CPMpy constraint
    AV = absvar(2)
    language = [AV[0] == AV[1], AV[0] != AV[1], AV[0] < AV[1], AV[0] > AV[1], AV[0] >= AV[1], AV[0] <= AV[1]]
    return (ProblemInstance(variables=x, language=language, name=f"random{seed}"),
            ConstraintOracle(list(set(toplevel_list(C)))))


def phased_project(n_phases=4, tasks=5, lags=(1, 3, 2), horizon=40, max_lag=5):
    """
    Phased project: every task of phase k ends at least lag_k before every task of phase k+1; the tasks of a phase
    are on different dates. Language: =, !=, x + p <= y (p = 0..max_lag).
    """
    X = cp.intvar(0, horizon, shape=(n_phases, tasks), name="t")
    C = [X[k, i] != X[k, j] for k in range(n_phases) for i in range(tasks) for j in range(i + 1, tasks)]
    C += [X[k, i] + lags[k] <= X[k + 1, j] for k in range(n_phases - 1) for i in range(tasks) for j in range(tasks)]
    AV = absvar(2)
    language = [AV[0] == AV[1], AV[0] != AV[1]] + [AV[0] + p <= AV[1] for p in range(0, max_lag + 1)]
    assert cp.Model(C).solve()
    X.clear()
    return (ProblemInstance(variables=X, language=language, name=f"phased_{n_phases}x{tasks}"),
            ConstraintOracle(list(set(toplevel_list(C)))))


def make_benchmark(name, seed):
    """
    Build one benchmark.

    :param name: zebra, murder, rlfap, rlfap_large, jigsaw6, random, phased_small or phased_large.
    :param seed: only the random benchmark depends on it.
    :return: (ProblemInstance, ConstraintOracle)
    """
    builders = {
        "zebra":        lambda: pycona_benchmarks.construct_zebra_problem(),
        "murder":       lambda: pycona_benchmarks.construct_murder_problem(),
        "rlfap":        lambda: rlfap(),
        "rlfap_large":  lambda: rlfap_large(),
        "jigsaw6":      lambda: jigsaw6(),
        "random":       lambda: random_csp(seed=seed),
        "phased_small": lambda: phased_project(),
        "phased_large": lambda: phased_project(n_phases=6, tasks=8, lags=(1, 3, 2, 4, 2), horizon=80),
    }
    return builders[name]()
