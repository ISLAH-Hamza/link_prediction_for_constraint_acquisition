"""Strict oracle of the paper."""
import cpmpy as cp
import pycona as ca
from pycona.utils import get_scope


class StrictOracle(ca.ConstraintOracle):
    """
    A recommendation query gets yes only if the constraint is in the target network (up to its writing:
    x != y is y != x, x < y is y > x). pycona's ConstraintOracle also answers yes to constraints that are only
    implied by the target network. Membership queries are answered as in pycona.
    """

    def __init__(self, constraints):
        super().__init__(constraints)
        self._by_scope = {}
        for t in self.constraints:
            self._by_scope.setdefault(frozenset(v.name for v in get_scope(t)), []).append(t)

    def answer_recommendation_query(self, c):
        for t in self._by_scope.get(frozenset(v.name for v in get_scope(c)), []):
            if not cp.Model([c, ~t]).solve() and not cp.Model([t, ~c]).solve():  # c and t are equivalent
                return True
        return False
