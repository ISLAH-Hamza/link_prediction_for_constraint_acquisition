"""P-QuAcq with pycona's candidate filter fixed, and the symmetric relation test."""
import cpmpy as cp
import networkx as nx
import pycona as ca
from cpmpy.transformations.get_variables import get_variables
from pycona.utils import get_relation, get_scope, replace_variables


def symmetric_relations(instance):
    """ For each relation of the language: True if r(x, y) and r(y, x) are equivalent (e.g. !=, ==, |x-y| > d). """
    X = list(instance.variables.flatten())
    a, b = cp.intvar(min(v.lb for v in X), max(v.ub for v in X), shape=2)
    flags = []
    for relation in instance.language:
        av = get_scope(relation)
        if len(av) != 2:
            flags.append(False)
            continue
        c1 = replace_variables(relation, {av[0]: a, av[1]: b})
        c2 = replace_variables(relation, {av[0]: b, av[1]: a})
        flags.append(not cp.Model((c1 & ~c2) | (~c1 & c2)).solve())
    return flags


def adamic_adar_recommend(env, r, alpha, stats):
    """ P-QuAcq's Predict&Ask on relation r: candidates by decreasing Adamic-Adar score, until alpha refusals. """
    instance = env.instance
    language = instance.language
    C = [c for c in instance.cl if get_relation(c, language) == r]
    Y = [v.name for v in get_variables(C)]
    G = nx.Graph()
    G.add_nodes_from(Y)
    G.add_edges_from(tuple(v.name for v in get_scope(c)) for c in C)
    B = [c for c in instance.bias if get_relation(c, language) == r and
         frozenset(v.name for v in get_scope(c)).issubset(frozenset(Y))]  # the fix: names on both sides
    D = [tuple(v.name for v in get_scope(c)) for c in B]
    failures = 0
    while D and failures < alpha:
        scores = [score for _, _, score in nx.adamic_adar_index(G, D)]
        best = scores.index(max(scores))
        c = B.pop(best)
        D.pop(best)
        stats["rec_aa"] += 1
        if env.ask_recommendation_query(c):
            stats["rec_aa_yes"] += 1
            env.add_to_cl(c)
            G.add_edge(*[v.name for v in get_scope(c)])
            failures = 0
        else:
            env.remove_from_bias(c)
            failures += 1


class PQuAcqFixed(ca.PQuAcq):
    """
    P-QuAcq (Daoudi et al., IJCAI 2016) with pycona's bug fixed: its candidate filter compared variable objects
    with variable names, so the candidate list was always empty. alpha (hard-coded to 4 in pycona) is a parameter.
    """

    def __init__(self, ca_env=None, alpha=4):
        super().__init__(ca_env)
        self.alpha = alpha
        self.stats = dict(n_qa=0, rec_aa=0, rec_aa_yes=0)

    def predictAsk(self, r):
        self.stats["n_qa"] += 1
        adamic_adar_recommend(self.env, r, self.alpha, self.stats)
