"""
ML-Ask, node-based variant (ML-QuAcq-N): relational GIN on the node features of the paper (Section 3.1.2) plus a
one-hot identity per variable, decoder on h_u || h_v, leak-free message/target edge split, SMOTE on the training
pair vectors, no fallback. Feature group "other_relations" (ablation): without it, the model sees the target relation
only (messages and degrees).
"""
import random

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
from imblearn.over_sampling import SMOTE
from torch_geometric.nn import GINConv

from .mlask_edge import MLPRec


class RGIN(nn.Module):
    """
    Relational GIN: layer l computes h_v' = ReLU( W_l h_v + sum over edge types t of GIN_{l,t}(h_v, N_t(v)) ),
    one edge type per relation and per direction. The decoder classifies h_u || h_v.
    """

    def __init__(self, in_dim, hid, n_types, n_layers):
        super().__init__()
        dims = [in_dim] + [hid] * n_layers
        self.convs = nn.ModuleList([
            nn.ModuleList([GINConv(nn.Sequential(nn.Linear(dims[l], hid), nn.ReLU(), nn.Linear(hid, hid)))
                           for _ in range(n_types)]) for l in range(n_layers)])
        self.selfs = nn.ModuleList([nn.Linear(dims[l], hid) for l in range(n_layers)])
        self.dec = nn.Sequential(nn.Linear(2 * hid, 32), nn.ReLU(), nn.Linear(32, 1))

    def pair_vectors(self, x, eis, pairs):
        """ Decoder inputs h_u || h_v of the pairs, after the GIN layers. """
        h = x
        for l, convs in enumerate(self.convs):
            out = self.selfs[l](h)
            for t, ei in enumerate(eis):
                if ei.numel() > 0:   # no constraint of this type yet: no message
                    out = out + convs[t](h, ei)
            h = torch.relu(out)
        return torch.cat([h[pairs[:, 0]], h[pairs[:, 1]]], dim=1)

    def decode(self, z):
        """ Logits of pair vectors h_u || h_v. """
        return self.dec(z).view(-1)

    def forward(self, x, eis, pairs):
        return self.decode(self.pair_vectors(x, eis, pairs))


class GINRec(MLPRec):
    """
    ML-Ask, node-based. Messages are passed along the learned constraints of every relation.
    Node features (Section 3.1.2 of the paper): for every relation, the in- and out-degree centrality in its
    directed graph; for the target relation, betweenness and in/out closeness; plus a constant bias column.

    No information leakage, with a three-way split of the positives, done once per training: msg_frac of them are
    message edges (the only learned constraints of the target relation in the graph used for training, so node
    features and message passing are computed once, on that graph); the others are target edges, split into training
    (1 - val_frac) and validation (val_frac). The negatives are split into training and validation the same way.
    All the training targets and training negatives are used at each epoch, and all the validation pairs in
    validation; class imbalance in training is handled by SMOTE on the pair vectors h_u || h_v (training pairs
    only, redrawn every smote_every epochs), or optionally by pos_weight in the loss.
    Training scores its pairs on the message graph; validation on the message graph plus the training targets; the
    candidates on the whole learned graph.
    Node identities (feature group "identity"): each node also gets a one-hot column for its variable, so look-alike
    nodes are told apart.
    Other relations (feature group "other_relations"): the learned constraints of the other relations of the language
    give messages and degree columns. Removed in the ablation: messages pass along the target relation only, and the
    degree columns are those of the target relation only.
    No fallback: as MLPRec.
    """

    NODE_FEATURE_GROUPS = ("degree", "betweenness", "closeness", "identity", "other_relations")

    def __init__(self, *args, num_layers=2, hidden=32, epochs=100, msg_frac=0.7, val_frac=0.2,
                 pos_weight=False, smote=True, smote_every=10, **kwargs):
        """
        :param msg_frac: share of the positives used as message edges.
        :param val_frac: share of the remaining positives (and of the negatives) used for validation.
        :param pos_weight: weight the positive class in the loss by (training negatives / training positives).
        :param smote: SMOTE on the training pair vectors h_u || h_v (minority class oversampled until balanced,
                      see smote_every); validation and candidates use real pairs only.
        :param smote_every: the synthetic vectors are drawn again every this many epochs and reused in between;
                            None: drawn once, at the first epoch.
        """
        super().__init__(*args, **kwargs)
        self.num_layers, self.hidden, self.epochs = num_layers, hidden, epochs
        self.msg_frac, self.val_frac, self.pos_weight = msg_frac, val_frac, pos_weight
        self.smote, self.smote_every = smote, smote_every
        self.stats.update(val_acc_sum=0.0, val_acc_max=0.0)   # validation accuracy of every training

    def _masked(self, Gd, r, exclude):
        """ Gd with the pairs of exclude removed (both directions) from the graph of relation r. """
        excl = set(exclude) | {(b, a) for a, b in exclude}
        if not excl:
            return Gd
        g = Gd[r].copy()
        g.remove_edges_from([e for e in list(g.edges()) if e in excl])
        return [g if i == r else G for i, G in enumerate(Gd)]

    def _relations(self, n_relations, r):
        """ Relations whose learned constraints the model sees: all of them, or r alone without other_relations. """
        return [r] if "other_relations" in self.drop else list(range(n_relations))

    def _typed_edges(self, Gd, r):
        """
        One edge index per edge type: a symmetric relation gives one type, another relation two (both ways).
        Only the relations of _relations (r alone when other_relations is dropped).
        """
        eis = []
        for r2 in self._relations(len(Gd), r):
            fw = list(Gd[r2].edges())
            for edges in ((fw,) if self._symf[r2] else (fw, [(b, a) for a, b in fw])):
                eis.append(torch.tensor(edges, dtype=torch.long).t().contiguous() if edges
                           else torch.empty((2, 0), dtype=torch.long))
        return eis

    def _node_feats(self, Gd, n, r):
        """
        Initial node features h^(0) of Section 3.1.2.

        :param Gd: one directed graph of learned constraints per relation (the hidden arcs already removed from r).
        :param n: number of variables.
        :param r: target relation.
        :return: tensor n x d: for every relation r2 of _relations, in- and out-degree centrality in Gd[r2]
                 (normalized by n - 1); for r, betweenness, in-closeness and out-closeness; a constant column.
        """
        cols = []
        if "degree" not in self.drop:
            for g2 in [Gd[r2] for r2 in self._relations(len(Gd), r)]:
                cols.append([g2.in_degree(u) / max(1, n - 1) for u in range(n)])
                cols.append([g2.out_degree(u) / max(1, n - 1) for u in range(n)])
        g = Gd[r]
        if "betweenness" not in self.drop:
            bc = nx.betweenness_centrality(g, normalized=True)
            cols.append([bc.get(u, 0.0) for u in range(n)])
        if "closeness" not in self.drop:
            ci = nx.closeness_centrality(g)                      # in-closeness: distances to u
            co = nx.closeness_centrality(g.reverse(copy=False))  # out-closeness: distances from u
            cols.append([ci.get(u, 0.0) for u in range(n)])
            cols.append([co.get(u, 0.0) for u in range(n)])
        cols.append([1.0] * n)  # constant bias
        return torch.tensor(np.array(cols, dtype=np.float32).T)

    def _view(self, Gd, n, r, exclude=()):
        """ Node features and edge indexes of Gd with the pairs of exclude hidden in relation r. """
        G = self._masked(Gd, r, exclude)
        x = self._node_feats(G, n, r)
        if "identity" not in self.drop:
            x = torch.cat([x, torch.eye(n)], dim=1)   # one column per variable: which variable the node is
        return x, self._typed_edges(G, r)

    @staticmethod
    def _smote(z, y, seed):
        """
        SMOTE on the training pair vectors: synthetic minority vectors until the classes are balanced.

        :param z: pair vectors h_u || h_v of the training pairs (with gradient).
        :param y: their labels.
        :param seed: seed of SMOTE.
        :return: (synthetic vectors, their labels), or (None, None) when there is nothing to add. They carry no
                 gradient, so the GIN layers learn from the real pairs only and the decoder from both.
        """
        labels = y.numpy().astype(int)
        minority = min(np.bincount(labels, minlength=2))
        if minority < 2 or minority == len(labels) - minority:
            return None, None
        Z, Y = SMOTE(random_state=seed, k_neighbors=min(5, minority - 1)).fit_resample(
            z.detach().numpy(), labels)
        return (torch.tensor(Z[len(labels):], dtype=torch.float32),
                torch.tensor(Y[len(labels):], dtype=torch.float32))

    def _split(self, pos, neg):
        """
        Three-way split of the positives and two-way split of the negatives, drawn with the method's seed.

        :param pos: learned pairs of the target relation; neg: excluded pairs of the target relation.
        :return: (message, train_pos, val_pos, train_neg, val_neg) as lists of pairs, or None when one of the
                 training or validation parts would be empty.
        """
        rng = random.Random(self.seed)
        pos, neg = rng.sample(pos, len(pos)), rng.sample(neg, len(neg))
        n_msg = int(self.msg_frac * len(pos))
        rest = pos[n_msg:]
        n_va_pos = max(1, int(round(self.val_frac * len(rest))))
        n_va_neg = max(1, int(round(self.val_frac * len(neg))))
        tr_pos, va_pos = rest[n_va_pos:], rest[:n_va_pos]
        tr_neg, va_neg = neg[n_va_neg:], neg[:n_va_neg]
        if not (tr_pos and va_pos and tr_neg and va_neg):
            return None
        return pos[:n_msg], tr_pos, va_pos, tr_neg, va_neg

    def predictAsk(self, r):
        self.stats["n_qa"] += 1
        instance, ids, sid, is_r = self._context(r)
        n = len(ids)
        pos = [sid(c) for c in instance.cl if is_r(c)]
        neg = [sid(c) for c in instance.excluded_cons if is_r(c)]
        if len(pos) < self.k // 2 or len(neg) < self.k // 2:
            self.stats["n_cold"] += 1
            return
        self._tic()
        torch.manual_seed(self.seed)
        random.seed(self.seed)
        np.random.seed(self.seed)
        Gu, Gd = self._graphs(instance, ids)

        split = self._split(pos, neg)
        if split is None:
            self._toc(False)
            return
        msg, tr_pos, va_pos, tr_neg, va_neg = split
        targets = tr_pos + va_pos
        x_tr, eis_tr = self._view(Gd, n, r, exclude=targets)                     # message edges only
        x_va, eis_va = self._view(Gd, n, r, exclude=[p for p in targets if p not in set(tr_pos)])
        x_inf, eis_inf = self._view(Gd, n, r)                                    # whole learned graph
        pairs_va = torch.tensor(va_pos + va_neg, dtype=torch.long)
        y_va = torch.tensor([1.0] * len(va_pos) + [0.0] * len(va_neg))
        pairs_tr = torch.tensor(tr_pos + tr_neg, dtype=torch.long)
        y_tr = torch.tensor([1.0] * len(tr_pos) + [0.0] * len(tr_neg))

        model = RGIN(x_inf.shape[1], self.hidden, len(eis_inf), self.num_layers)
        opt = torch.optim.Adam(model.parameters(), lr=0.01)
        weight = torch.tensor(len(tr_neg) / len(tr_pos)) if self.pos_weight else None
        lossf = nn.BCEWithLogitsLoss(pos_weight=weight)

        model.train()
        synthetic, y_synthetic = None, None
        for epoch in range(self.epochs):
            opt.zero_grad()
            z = model.pair_vectors(x_tr, eis_tr, pairs_tr)
            y_epoch = y_tr
            if self.smote:
                if epoch == 0 or (self.smote_every and epoch % self.smote_every == 0):
                    synthetic, y_synthetic = self._smote(z, y_tr, self.seed + epoch)
                if synthetic is not None:
                    z, y_epoch = torch.cat([z, synthetic], dim=0), torch.cat([y_tr, y_synthetic])
            lossf(model.decode(z), y_epoch).backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            acc = ((torch.sigmoid(model(x_va, eis_va, pairs_va)) > 0.5).float() == y_va).float().mean().item()
        self.stats["val_acc_sum"] += acc
        self.stats["val_acc_max"] = max(self.stats["val_acc_max"], acc)
        self._toc(acc >= self.tau)
        if acc < self.tau:
            return

        cands = sorted([c for c in instance.bias if is_r(c)], key=str)
        if not cands:
            return
        CP = torch.tensor([sid(c) for c in cands], dtype=torch.long)
        with torch.no_grad():
            probs = torch.sigmoid(model(x_inf, eis_inf, CP)).numpy()
        self._ask_in_order(cands, probs)