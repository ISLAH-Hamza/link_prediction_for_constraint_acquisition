"""
ML-Ask, edge-based variant (ML-QuAcq-E), as in the notebook: no Adamic-Adar fallback, edge features
jaccard, resource allocation, in/out degrees, opposite-arc indicator, other relations.
"""
import time

import networkx as nx
import numpy as np
import pycona as ca
from imblearn.over_sampling import SMOTE
from pycona.utils import get_relation, get_scope
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from .pquacq import symmetric_relations


def _jaccard(Gu, u, v):
    preds = list(nx.jaccard_coefficient(Gu, [(u, v)]))
    return preds[0][2] if preds else 0.0


def _resource_allocation(Gu, u, v):
    try:
        preds = list(nx.resource_allocation_index(Gu, [(u, v)]))
        return preds[0][2] if preds else 0.0
    except Exception:
        return 0.0


def edge_features(r, u, v, Gu, Gd, groups, drop):
    """
    Feature vector of the pair (u, v) for relation r.

    :param Gu: one undirected constraint graph per relation of the language.
    :param Gd: one directed constraint graph per relation (a symmetric relation gives two opposite arcs).
    :param groups: names of the feature groups, in the order of the vector.
    :param drop: names of groups left out.
    """
    compute = {
        "jaccard": lambda: [_jaccard(Gu[r], u, v)],
        "resource_allocation": lambda: [_resource_allocation(Gu[r], u, v)],
        "degree": lambda: [Gd[r].out_degree(u), Gd[r].in_degree(u), Gd[r].out_degree(v), Gd[r].in_degree(v)],
        # delta_r(v, u): the opposite arc is already learned for r (always 0 for a symmetric relation,
        # whose two arcs are removed together for a positive and are both absent for a candidate)
        "opposite_arc": lambda: [float(Gd[r].has_edge(v, u))],
        # what is already known about the pair in each other relation: 3 values per relation
        "other_relations": lambda: [x for r2 in range(len(Gu)) if r2 != r
                                    for x in (float(Gd[r2].has_edge(u, v)), float(Gd[r2].has_edge(v, u)),
                                              _jaccard(Gu[r2], u, v))],
    }
    f = []
    for name in groups:
        if name not in drop:
            f += compute[name]()
    return f or [0.0]


class MLPRec(ca.PQuAcq):
    """
    ML-Ask, edge-based. After each learned constraint of relation r, a classifier is trained on the constraints of r
    already learned (positives) and excluded (negatives); the candidates of r are then asked by decreasing
    predicted probability, until alpha consecutive refusals.

    No information leakage: a positive is described in the graph without its own edge (a candidate is never an
    edge of the graph either). The validation split is made before SMOTE.
    No fallback: while the model has fewer than k/2 positives or k/2 negatives, or fails the tau test, no
    recommendation is asked.
    cost_aware: a candidate is asked only if p * cost > 1, cost = membership queries per Predict&Ask call so far.
    """

    FEATURE_GROUPS = ("jaccard", "resource_allocation", "degree", "opposite_arc", "other_relations")

    def __init__(self, ca_env=None, alpha=4, tau=0.7, k=10, seed=42, drop=(), cost_aware=True, sym_arcs=True):
        super().__init__(ca_env)
        self.alpha, self.tau, self.k, self.seed = alpha, tau, k, seed
        self.drop = set(drop)
        self.cost_aware = cost_aware
        # sym_arcs: convention of the paper, a symmetric relation gives two opposite arcs
        self.sym_arcs, self._symf, self._symkey = sym_arcs, None, None
        self.stats = dict(n_qa=0, n_cold=0, n_train=0, n_model=0, train_time_sum=0.0, train_time_max=0.0,
                          rec_model=0, rec_model_yes=0, skipped=0)

    # ------------------------------------------------------------------ graphs
    def _graphs(self, instance, ids):
        """ For each relation: an undirected and a directed graph of the learned constraints. """
        L = len(instance.language)
        if self._symkey != id(instance.language):
            self._symf = symmetric_relations(instance) if self.sym_arcs else [False] * L
            self._symkey = id(instance.language)
        Gu = [nx.Graph() for _ in range(L)]
        Gd = [nx.DiGraph() for _ in range(L)]
        for g in Gu + Gd:
            g.add_nodes_from(ids.values())
        for c in instance.cl:
            scope = get_scope(c)
            if len(scope) != 2:
                continue
            r = get_relation(c, instance.language)
            a, b = ids[scope[0].name], ids[scope[1].name]
            Gu[r].add_edge(a, b)
            Gd[r].add_edge(a, b)
            if self._symf[r]:
                Gd[r].add_edge(b, a)
        return Gu, Gd

    def _feats(self, r, a, b, Gu, Gd, remove=False):
        """ Features of the pair (a, b) for relation r. remove=True: the edge (a, b) is removed first (positive). """
        if remove:
            g, d = Gu[r].copy(), Gd[r].copy()
            if g.has_edge(a, b):
                g.remove_edge(a, b)
            if d.has_edge(a, b):
                d.remove_edge(a, b)
            if self._symf[r] and d.has_edge(b, a):
                d.remove_edge(b, a)
            Gu = [g if i == r else G for i, G in enumerate(Gu)]
            Gd = [d if i == r else G for i, G in enumerate(Gd)]
        return edge_features(r, a, b, Gu, Gd, self.FEATURE_GROUPS, self.drop)

    # ------------------------------------------------------------------ helpers
    def _tic(self):
        self._t0 = time.perf_counter()

    def _toc(self, used):
        """ End of a training (features + fit); used = the model passed the tau test. """
        dt = time.perf_counter() - self._t0
        s = self.stats
        s["n_train"] += 1
        s["n_model"] += int(used)
        s["train_time_sum"] += dt
        s["train_time_max"] = max(s["train_time_max"], dt)

    def _context(self, r):
        instance = self.env.instance
        language = instance.language
        ids = {v.name: i for i, v in enumerate(instance.variables.flatten())}

        def sid(c):
            scope = get_scope(c)
            return ids[scope[0].name], ids[scope[1].name]

        def is_r(c):
            return len(get_scope(c)) == 2 and get_relation(c, language) == r

        return instance, ids, sid, is_r

    def _cost(self):
        return self.env.metrics.membership_queries_count / max(1, self.stats["n_qa"])

    def _ask_in_order(self, cands, probs):
        order = sorted(zip(cands, probs), key=lambda t: t[1])
        failures = 0
        while order and failures < self.alpha:
            c, p = order.pop()
            if self.cost_aware and p * self._cost() <= 1:   # the next candidate is not worth a query
                self.stats["skipped"] += 1 + len(order)
                break
            self.stats["rec_model"] += 1
            if self.env.ask_recommendation_query(c):
                self.stats["rec_model_yes"] += 1
                self.env.add_to_cl(c)
                failures = 0
            else:
                self.env.remove_from_bias(c)
                failures += 1

    # ------------------------------------------------------------------ ML-Ask
    def predictAsk(self, r):
        self.stats["n_qa"] += 1
        instance, ids, sid, is_r = self._context(r)
        pos = [c for c in instance.cl if is_r(c)]
        neg = [c for c in instance.excluded_cons if is_r(c)]
        if len(pos) < self.k // 2 or len(neg) < self.k // 2:
            self.stats["n_cold"] += 1
            return
        self._tic()
        Gu, Gd = self._graphs(instance, ids)
        X = np.array([self._feats(r, *sid(c), Gu, Gd, remove=True) for c in pos] +
                     [self._feats(r, *sid(c), Gu, Gd) for c in neg], float)
        y = np.array([1] * len(pos) + [0] * len(neg))

        def make():
            return MLPClassifier(hidden_layer_sizes=(50, 10), max_iter=500, alpha=0.1, activation="relu",
                                 solver="adam", learning_rate="adaptive", learning_rate_init=0.1,
                                 random_state=self.seed)

        try:  # validation: split BEFORE any oversampling
            Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.2, random_state=self.seed, stratify=y)
            Xtr, ytr = SMOTE(random_state=self.seed,
                             k_neighbors=min(5, min(np.bincount(ytr)) - 1)).fit_resample(Xtr, ytr)
            sc = StandardScaler().fit(Xtr)
            acc = (make().fit(sc.transform(Xtr), ytr).predict(sc.transform(Xva)) == yva).mean()
        except ValueError:
            self._toc(False)
            return
        if acc < self.tau:
            self._toc(False)
            return
        try:
            Xf, yf = SMOTE(random_state=self.seed,
                           k_neighbors=min(5, min(np.bincount(y)) - 1)).fit_resample(X, y)
        except ValueError:
            Xf, yf = X, y
        sc = StandardScaler().fit(Xf)
        clf = make().fit(sc.transform(Xf), yf)
        self._toc(True)

        cands = sorted([c for c in instance.bias if is_r(c)], key=str)
        if not cands:
            return
        P = clf.predict_proba(sc.transform(np.array([self._feats(r, *sid(c), Gu, Gd) for c in cands],
                                                     float)))[:, 1]
        self._ask_in_order(cands, P)
