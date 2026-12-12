"""
Fixes to PyConA 0.4.3 / CPMpy, applied by apply_patches() at the start of every run (same as the notebook).

1. Every OR-Tools call gets num_workers cores (pycona asks for 8 or for all the cores; with one run per core
   they would compete). The same for every method.
2. PQGen.generate when |B| > blimit: the variables of Y that appear in no learned constraint stayed without a value
   and the query crashed. An always-true constraint over all the variables of Y fixes it.
3. MQuAcq-2 (GrowAcq's default inner algorithm) assumed every learned constraint is binary.
"""
import cpmpy as cp
import pycona.active_algorithms.mquacq2 as mquacq2_module
import pycona.query_generation.pqgen as pqgen_module
from cpmpy.solvers.ortools import CPM_ortools
from cpmpy.transformations.get_variables import get_variables
from pycona.utils import get_con_subset, get_scope


def _make_solve(original, num_workers):
    def solve(self, time_limit=None, *args, **kwargs):
        kwargs["num_workers"] = num_workers
        return original(self, time_limit, *args, **kwargs)
    return solve


def _make_pqgen_generate(original):
    def generate(self, X=None):
        if X is None:
            X = self.env.instance.X
        instance = self.env.instance
        B = get_con_subset(instance.bias, X)
        if not self.partial and len(B) > self.blimit:
            lY = list(frozenset(get_variables(B)))
            Cl = get_con_subset(instance.cl, frozenset(lY))
            cover = cp.sum(lY) >= sum(int(v.lb) for v in lY)  # always true, mentions every variable of Y
            s = cp.SolverLookup.get("ortools", cp.Model(Cl + [cover]))
            if s.solve() and not all(c.value() for c in B):
                return lY
            self.partial = True
        return original(self, X)
    return generate


def _mquacq2_find_neighbours(self):
    for c in self.env.instance.cl:
        scope = get_scope(c)
        if len(scope) != 2:
            continue
        i = self.hashX.index(hash(scope[0]))
        j = self.hashX.index(hash(scope[1]))
        self.cl_neighbours[i][j] = True
        self.cl_neighbours[j][i] = True


def apply_patches(num_workers):
    """
    Apply the three fixes. Safe to call more than once: the original PyConA functions are kept the first time.

    :param num_workers: number of OR-Tools workers per solver call (1 when every run has its own core).
    """
    if not hasattr(CPM_ortools, "_original_solve"):
        CPM_ortools._original_solve = CPM_ortools.solve
        pqgen_module.PQGen._original_generate = pqgen_module.PQGen.generate
    CPM_ortools.solve = _make_solve(CPM_ortools._original_solve, num_workers)
    pqgen_module.PQGen.generate = _make_pqgen_generate(pqgen_module.PQGen._original_generate)
    mquacq2_module.MQuAcq2.find_neighbours = _mquacq2_find_neighbours
