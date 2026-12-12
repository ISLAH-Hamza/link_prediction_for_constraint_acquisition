"""
Plan of the campaign: every run of the paper, as a list of configurations.

A configuration keeps only the parameters its method uses, so the same run asked by two experiments has the same key
and is executed once (its "blocks" list says which experiments use it). The key is also the result file name.

Blocks (see the paper):
  main       Table 1, Appendix A, Section 5.4   framework quacq, quacq / mquacq2 / pquacq / mlp / gin
  growacq    Table 2 and Table 3                frameworks growacq_plain and growacq_guided, same five methods
  alpha      Tables 4-11                        pquacq / mlp / gin, alpha in 1..5
  features   Appendix B (Tables 20-21)          one feature group removed at a time (gin: degree, betweenness,
                                                closeness, identity = one-hot variable index, other_relations =
                                                messages and degrees of the target relation only), and the groups
                                                of FEATURE_GROUP_ABLATIONS removed together
  layers     Appendix C (Fig. 5)                gin, 1..4 layers
  k          Appendix D (Fig. 6)                mlp / gin, k in 10..50
  new        Appendix E (Tables 22-23)          mlp without other relations; mlp / gin without the cost test
  tau        Appendix F (Table 24, Fig. 7)      mlp / gin, tau in 0.5, 0.7, 0.9
  cost_growacq  (Fig. 8)                        mlp / gin with cost_aware=False in growacq_plain and growacq_guided
                                                (cost_aware=True: the runs of the growacq block)
  features_growacq                              feature ablation of the features and new blocks (other relations
                                                included), in growacq_plain and growacq_guided (the full-feature runs
                                                are those of the growacq block)

Every block runs on all eight benchmarks (RLFAP (L) and Murder included).
"""

REC_METHODS = ("pquacq", "mlp", "gin")   # methods with recommendation queries (alpha)
ML_METHODS = ("mlp", "gin")              # methods with a learned predictor (k, tau, drop, cost_aware, sym_arcs)
METHODS = ("quacq", "mquacq2", "pquacq", "mlp", "gin")
FRAMEWORKS = ("quacq", "growacq_plain", "growacq_guided")
# feature groups removed together in the ablation: (method, groups)
FEATURE_GROUP_ABLATIONS = (
    ("mlp", ("jaccard", "resource_allocation", "opposite_arc")),   # ML-QuAcq-E: the edge-level features of r
    ("gin", ("degree", "betweenness", "closeness")),                # ML-QuAcq-N: the centralities
)

MAIN_BENCHES = ("zebra", "murder", "rlfap", "rlfap_large", "jigsaw6", "random", "phased_small", "phased_large")
APPENDIX_BENCHES = MAIN_BENCHES   # every benchmark is in every study


def make_config(bench, method, seed, framework="quacq", alpha=4, k=10, tau=0.7, num_layers=2, drop=(),
                cost_aware=True, sym_arcs=True, oracle="strict"):
    """
    One run, as a dict. The default values are the reference configuration of the paper.
    Parameters that a method does not use are left out of the dict and of its key.
    """
    cfg = dict(bench=bench, method=method, seed=seed, framework=framework, oracle=oracle)
    if method in REC_METHODS:
        cfg["alpha"] = alpha
    if method in ML_METHODS:
        cfg.update(k=k, tau=tau, drop="+".join(sorted(drop)), cost_aware=cost_aware, sym_arcs=sym_arcs)
    if method == "gin":
        cfg["num_layers"] = num_layers
    head = [framework, bench, method]
    params = [f"{name}-{cfg[name]}" for name in sorted(cfg) if name not in ("bench", "method", "framework", "seed")]
    cfg["key"] = "__".join(head + params + [f"s{seed}"])
    return cfg


def run_cost(cfg, bench_cost, method_cost):
    """ Relative cost of a run, used only to start the longest runs first and to balance the nodes. """
    factor = 1.5 if cfg["framework"] != "quacq" else 1.0
    return bench_cost.get(cfg["bench"], 1.0) * method_cost.get(cfg["method"], 1.0) * factor


def experiment_configs(bench, seed, main_benches, appendix_benches):
    """ All the (block, config) pairs of one benchmark and one seed. """
    out = []

    def add(block, method, **kw):
        out.append((block, make_config(bench, method, seed, **kw)))

    if bench in main_benches:
        for m in METHODS:
            add("main", m)
            add("growacq", m, framework="growacq_plain")
            add("growacq", m, framework="growacq_guided")
        # effect of the cost-aware rule inside GrowAcq (the rule-on runs are those of the growacq block)
        for m in ML_METHODS:
            for fw in ("growacq_plain", "growacq_guided"):
                add("cost_growacq", m, framework=fw, cost_aware=False)
    if bench in appendix_benches:
        for m in REC_METHODS:
            for a in (1, 2, 3, 4, 5):
                add("alpha", m, alpha=a)
        add("features", "pquacq")
        add("features", "mlp")
        add("features", "gin")
        for g in ("jaccard", "resource_allocation", "degree", "opposite_arc"):
            add("features", "mlp", drop=(g,))
        for g in ("degree", "betweenness", "closeness", "identity", "other_relations"):
            add("features", "gin", drop=(g,))
        for m, drop in FEATURE_GROUP_ABLATIONS:   # several groups removed together
            add("features", m, drop=drop)
        for layers in (1, 2, 3, 4):
            add("layers", "gin", num_layers=layers)
        for m in ML_METHODS:
            for k in (10, 20, 30, 40, 50):
                add("k", m, k=k)
            for t in (0.5, 0.7, 0.9):
                add("tau", m, tau=t)
            add("new", m)
            add("new", m, cost_aware=False)
        add("new", "mlp", drop=("other_relations",))
        for fw in ("growacq_plain", "growacq_guided"):
            add("features_growacq", "pquacq", framework=fw)
            add("features_growacq", "mlp", framework=fw)
            add("features_growacq", "gin", framework=fw)
            for g in ("jaccard", "resource_allocation", "degree", "opposite_arc"):
                add("features_growacq", "mlp", framework=fw, drop=(g,))
            add("features_growacq", "mlp", framework=fw, drop=("other_relations",))
            for g in ("degree", "betweenness", "closeness", "identity", "other_relations"):
                add("features_growacq", "gin", framework=fw, drop=(g,))
            for m, drop in FEATURE_GROUP_ABLATIONS:
                add("features_growacq", m, framework=fw, drop=drop)
    return out


def make_plan(benches=MAIN_BENCHES, seeds=tuple(range(30)), seeds_by_bench=None, blocks=None,
              main_benches=MAIN_BENCHES, appendix_benches=APPENDIX_BENCHES):
    """
    The campaign as a list of configurations, duplicates merged, longest runs first.

    :param benches: benchmarks to include.
    :param seeds: seeds of every benchmark, except those given in seeds_by_bench.
    :param seeds_by_bench: dict bench -> seeds, for benchmarks that need other seeds (default: none, every
                           benchmark gets the seeds of the seeds argument).
    :param blocks: keep only the runs used by these blocks (None: all of them).
    :param main_benches: benchmarks of the main tables (blocks main and growacq).
    :param appendix_benches: benchmarks of the sensitivity studies and ablations.
    :return: list of configurations, each with "key", "blocks" and "cost".
    """
    if seeds_by_bench is None:
        seeds_by_bench = {}
    bench_cost = {"phased_large": 25, "rlfap_large": 10, "jigsaw6": 4, "rlfap": 3,
                  "phased_small": 2, "zebra": 1, "random": 0.5}
    method_cost = {"quacq": 1, "mquacq2": 1, "pquacq": 0.7, "mlp": 0.8, "gin": 2.5}
    merged = {}
    for b in benches:
        for s in seeds_by_bench.get(b, seeds):
            for block, cfg in experiment_configs(b, s, main_benches, appendix_benches):
                if blocks is not None and block not in blocks:
                    continue
                if cfg["key"] in merged:
                    merged[cfg["key"]]["blocks"] = sorted(set(merged[cfg["key"]]["blocks"]) | {block})
                else:
                    cfg["blocks"] = [block]
                    cfg["cost"] = run_cost(cfg, bench_cost, method_cost)
                    merged[cfg["key"]] = cfg
    return sorted(merged.values(), key=lambda c: -c["cost"])