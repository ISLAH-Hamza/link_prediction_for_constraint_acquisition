"""Learning methods: relation symmetry, edge features, ML-QuAcq-N split / SMOTE / network, method builder."""
import networkx as nx
import numpy as np
import pycona as ca
import pytest
import torch

from mlquacq.benchmarks import make_benchmark
from mlquacq.experiments.plan import make_config
from mlquacq.experiments.run_one import build, converged, guided_env
from mlquacq.methods.mlask_edge import MLPRec, edge_features
from mlquacq.methods.mlask_node import RGIN, GINRec
from mlquacq.methods.pquacq import PQuAcqFixed, symmetric_relations


# ---------------------------------------------------------------- symmetric relations
def test_symmetric_relations_rlfap():
    instance, _ = make_benchmark("rlfap", 0)
    assert symmetric_relations(instance) == [True] * 11   # =, != and |x - y| > p are all symmetric


def test_symmetric_relations_random():
    instance, _ = make_benchmark("random", 0)
    assert symmetric_relations(instance) == [True, True, False, False, False, False]   # ==, !=, <, >, >=, <=


# ---------------------------------------------------------------- edge features
def _two_relation_graphs():
    """ Relation 0: path 0-1-2 (symmetric, two arcs per edge); relation 1: arc 0 -> 2. """
    Gu = [nx.Graph(), nx.Graph()]
    Gd = [nx.DiGraph(), nx.DiGraph()]
    for g in Gu + Gd:
        g.add_nodes_from(range(4))
    for a, b in [(0, 1), (1, 2)]:
        Gu[0].add_edge(a, b)
        Gd[0].add_edge(a, b)
        Gd[0].add_edge(b, a)
    Gu[1].add_edge(0, 2)
    Gd[1].add_edge(0, 2)
    return Gu, Gd


def test_edge_features_full_vector():
    Gu, Gd = _two_relation_graphs()
    f = edge_features(0, 0, 2, Gu, Gd, MLPRec.FEATURE_GROUPS, set())
    # jaccard, resource allocation, 4 degrees, opposite arc, 3 values for the other relation
    assert len(f) == 1 + 1 + 4 + 1 + 3
    assert f[0] == pytest.approx(1.0)          # 0 and 2 share their only neighbour
    assert f[1] == pytest.approx(0.5)          # through node 1, of degree 2
    assert f[2:6] == [1, 1, 1, 1]
    assert f[6] == 0.0
    assert f[7:10] == [1.0, 0.0, 0.0]          # arc 0 -> 2 in relation 1, not 2 -> 0


def test_edge_features_drop():
    Gu, Gd = _two_relation_graphs()
    groups = MLPRec.FEATURE_GROUPS
    assert len(edge_features(0, 0, 2, Gu, Gd, groups, {"other_relations"})) == 7
    assert len(edge_features(0, 0, 2, Gu, Gd, groups, {"degree", "jaccard"})) == 5
    assert edge_features(0, 0, 2, Gu, Gd, groups, set(groups)) == [0.0]


def test_positive_features_hide_their_own_edge_without_touching_the_graphs():
    Gu, Gd = _two_relation_graphs()
    rec = MLPRec(seed=0)
    rec._symf = [True, False]
    f = rec._feats(0, 0, 1, Gu, Gd, remove=True)
    assert f[2:6] == [0, 0, 1, 1]              # node 0 has no arc left in relation 0
    assert Gu[0].has_edge(0, 1) and Gd[0].has_edge(0, 1) and Gd[0].has_edge(1, 0)


def test_mlprec_defaults():
    rec = MLPRec()
    assert (rec.alpha, rec.tau, rec.k, rec.seed, rec.cost_aware, rec.sym_arcs) == (4, 0.7, 10, 42, True, True)
    assert rec.stats["n_qa"] == 0


def test_pquacq_alpha():
    assert PQuAcqFixed().alpha == 4
    assert PQuAcqFixed(alpha=2).alpha == 2


# ---------------------------------------------------------------- ML-QuAcq-N
def test_gin_split_sizes_and_determinism():
    rec = GINRec(seed=1)
    pos = [(i, i + 1) for i in range(20)]
    neg = [(i, i + 2) for i in range(20)]
    msg, tr_pos, va_pos, tr_neg, va_neg = rec._split(pos, neg)
    assert (len(msg), len(tr_pos), len(va_pos), len(tr_neg), len(va_neg)) == (14, 5, 1, 16, 4)
    assert sorted(msg + tr_pos + va_pos) == pos and sorted(tr_neg + va_neg) == neg
    assert rec._split(pos, neg) == GINRec(seed=1)._split(pos, neg)


def test_gin_split_too_small():
    assert GINRec()._split([(0, 1), (1, 2)], [(0, 2), (1, 3)]) is None


def test_gin_smote_balances_classes():
    z = torch.randn(12, 4)
    y = torch.tensor([1.0] * 3 + [0.0] * 9)
    Z, Y = GINRec._smote(z, y, seed=0)
    assert Z.shape == (6, 4) and torch.all(Y == 1.0)
    assert GINRec._smote(z, torch.tensor([1.0] * 6 + [0.0] * 6), 0) == (None, None)
    assert GINRec._smote(z, torch.tensor([1.0] + [0.0] * 11), 0) == (None, None)


def test_gin_typed_edges_and_node_features():
    _, Gd = _two_relation_graphs()
    rec = GINRec()
    rec._symf = [True, False]
    eis = rec._typed_edges(Gd, 0)
    assert len(eis) == 3                       # symmetric relation 0: one type; relation 1: two directions
    x, eis = rec._view(Gd, 4, 0)
    # degrees (2 per relation), betweenness, 2 closeness, bias, then 4 identity columns
    assert x.shape == (4, 4 + 1 + 2 + 1 + 4)
    rec.drop = {"other_relations", "identity"}
    x, eis = rec._view(Gd, 4, 0)
    assert x.shape == (4, 2 + 1 + 2 + 1) and len(eis) == 1


def test_gin_masked_hides_both_directions():
    _, Gd = _two_relation_graphs()
    G = GINRec()._masked(Gd, 0, [(0, 1)])
    assert not G[0].has_edge(0, 1) and not G[0].has_edge(1, 0) and Gd[0].has_edge(0, 1)


def test_rgin_shapes_with_empty_edge_type():
    torch.manual_seed(0)
    model = RGIN(in_dim=5, hid=8, n_types=2, n_layers=2)
    x = torch.randn(4, 5)
    eis = [torch.tensor([[0, 1], [1, 2]]), torch.empty((2, 0), dtype=torch.long)]
    pairs = torch.tensor([[0, 3], [1, 2], [2, 0]])
    assert model.pair_vectors(x, eis, pairs).shape == (3, 16)
    assert model(x, eis, pairs).shape == (3,)


def test_gin_defaults():
    rec = GINRec(num_layers=3)
    assert (rec.num_layers, rec.hidden, rec.epochs, rec.msg_frac, rec.val_frac) == (3, 32, 100, 0.7, 0.2)
    assert rec.smote and rec.smote_every == 10 and not rec.pos_weight
    assert "val_acc_sum" in rec.stats


# ---------------------------------------------------------------- builder
@pytest.mark.parametrize("method, cls", [
    ("quacq", ca.QuAcq), ("mquacq2", ca.MQuAcq2), ("pquacq", PQuAcqFixed), ("mlp", MLPRec), ("gin", GINRec),
])
def test_build_quacq_framework(method, cls):
    algo = build(make_config("zebra", method, 0))
    assert type(algo) is cls


@pytest.mark.parametrize("framework", ["growacq_plain", "growacq_guided"])
@pytest.mark.parametrize("method, cls", [
    ("quacq", ca.QuAcq), ("mquacq2", ca.MQuAcq2), ("pquacq", PQuAcqFixed), ("mlp", MLPRec), ("gin", GINRec),
])
def test_build_growacq(framework, method, cls):
    algo = build(make_config("zebra", method, 0, framework=framework))
    assert isinstance(algo, ca.GrowAcq) and type(algo.inner_algorithm) is cls
    assert isinstance(algo.env, ca.ProbaActiveCAEnv) == (framework == "growacq_guided")


def test_build_passes_parameters():
    algo = build(make_config("zebra", "gin", 3, alpha=2, k=20, tau=0.5, num_layers=4, drop=("degree", "identity"),
                             cost_aware=False))
    assert (algo.alpha, algo.k, algo.tau, algo.seed, algo.num_layers, algo.cost_aware) == (2, 20, 0.5, 3, 4, False)
    assert algo.drop == {"degree", "identity"}


def test_build_unknown_method():
    with pytest.raises(ValueError):
        build(dict(make_config("zebra", "quacq", 0), method="nope"))


def test_guided_env_uses_probabilities_everywhere():
    from pycona.find_constraint.findc_obj import findc_obj_proba
    from pycona.find_scope.findscope_obj import split_proba
    env = guided_env()
    assert isinstance(env, ca.ProbaActiveCAEnv)
    assert env.find_scope._split_func is split_proba
    assert env.findc._obj is findc_obj_proba


def test_converged():
    _, oracle = make_benchmark("random", 0)
    target = list(oracle.constraints)
    assert converged(target[::-1], target)
    assert not converged(target[1:], target)
    assert np.all([converged([c], [c]) for c in target[:3]])
