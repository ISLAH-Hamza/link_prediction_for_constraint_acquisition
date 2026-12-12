"""
Run ONE configuration and write its result in <out_dir>/<key>.json (or <out_dir>/_errors/<key>.json on failure).
Usage: python -m mlquacq.experiments.run_one '<config json>' <out_dir> [solver_workers]
If the result file already exists, nothing is done (resume after a crash).
"""
import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")   # one core per run: set before numpy / torch are imported

import json
import random
import sys
import time
import traceback
import warnings

import numpy as np


def guided_env():
    """
    ProbaActiveCAEnv with the probability guidance in all three components.

    pycona's ProbaActiveCAEnv() only sets the probability objective of PQ-Gen: its parent builds FindScope2() and
    FindC() with their defaults, split_half and findc_obj_splithalf (FindScope2 picks split_proba only when it is
    given a ProbaActiveCAEnv at construction, and it is given none). Here FindScope2 splits with split_proba and
    FindC generates its queries with findc_obj_proba, both reading the env's bias_proba, as in Tsouros et al.
    """
    import pycona as ca
    from pycona.find_constraint.findc_obj import findc_obj_proba
    from pycona.find_scope.findscope_obj import split_proba
    return ca.ProbaActiveCAEnv(find_scope=ca.FindScope2(split_func=split_proba),
                               findc=ca.FindC(findc_obj=findc_obj_proba))


def build(cfg):
    """
    The learning algorithm of a configuration (made by plan.make_config).
    framework "quacq" = the method alone; "growacq_plain" = inside GrowAcq (ActiveCAEnv);
    "growacq_guided" = inside GrowAcq with the guidance of Tsouros et al. in PQ-Gen, FindScope and FindC
    (see guided_env).
    method "mquacq2" inside GrowAcq = GrowAcq's default inner algorithm.
    """
    import pycona as ca
    m, fw = cfg["method"], cfg["framework"]

    def ml_kwargs():
        return dict(alpha=cfg["alpha"], k=cfg["k"], tau=cfg["tau"], seed=cfg["seed"],
                    drop=tuple(cfg["drop"].split("+")) if cfg["drop"] else (),
                    cost_aware=cfg["cost_aware"], sym_arcs=cfg["sym_arcs"])

    def make_inner():
        if m == "quacq":
            return ca.QuAcq()
        if m == "mquacq2":
            return ca.MQuAcq2() if fw == "quacq" else None   # None: GrowAcq builds its default MQuAcq-2
        if m == "pquacq":
            from ..methods.pquacq import PQuAcqFixed
            return PQuAcqFixed(alpha=cfg["alpha"])
        if m == "mlp":
            from ..methods.mlask_edge import MLPRec
            return MLPRec(**ml_kwargs())
        if m == "gin":
            from ..methods.mlask_node import GINRec   # torch is imported only for the GIN runs
            return GINRec(num_layers=cfg["num_layers"], **ml_kwargs())
        raise ValueError(f"unknown method {m}")

    inner = make_inner()
    if fw == "quacq":
        return inner
    env = guided_env() if fw == "growacq_guided" else ca.ActiveCAEnv()
    return ca.GrowAcq(ca_env=env, inner_algorithm=inner) if inner is not None else ca.GrowAcq(ca_env=env)


def converged(learned, target):
    """ The learned network is equivalent to the target: each constraint of one is implied by the other. """
    import cpmpy as cp

    def implies(A, B):
        for c in B:
            m = cp.Model(list(A))
            m += ~c
            if m.solve():
                return False
        return True
    return implies(learned, target) and implies(target, learned)


def cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return ""


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    if "torch" in sys.modules:
        sys.modules["torch"].manual_seed(seed)


def execute(cfg, solver_workers):
    """ Run the configuration; return its result row. """
    from ..benchmarks import make_benchmark
    from ..patches import apply_patches
    from ..oracle import StrictOracle

    apply_patches(solver_workers)
    if cfg["method"] == "gin":
        import torch
        torch.set_num_threads(1)
    seed_everything(cfg["seed"])
    res = {k: v for k, v in cfg.items() if k not in ("cost",)}
    res["host"] = os.uname().nodename
    res["cpu"] = cpu_model()
    t0 = time.time()
    instance, oracle = make_benchmark(cfg["bench"], cfg["seed"])
    if cfg["oracle"] == "strict":
        oracle = StrictOracle(oracle.constraints)
    rec = {"yes": 0, "no": 0}   # answers to the recommendation queries
    original_answer = oracle.answer_recommendation_query

    def counted(c):
        a = bool(original_answer(c))
        rec["yes" if a else "no"] += 1
        return a

    oracle.answer_recommendation_query = counted
    known = list(instance.cl)   # constraints given at the start (e.g. two clues of PyConA's Zebra)
    algo = build(cfg)
    learned = algo.learn(instance, oracle=oracle)
    m = algo.env.metrics
    res.update(status="ok", membership=m.membership_queries_count, recommendation=m.recommendation_queries_count,
               total=m.membership_queries_count + m.recommendation_queries_count,
               n_target=len(oracle.constraints), n_learned=len(learned.cl), rec_yes=rec["yes"], rec_no=rec["no"],
               top_level=m.top_lvl_queries, findscope=m.findscope_queries, findc=m.findc_queries,
               generation_time=round(m.generation_time, 2), max_waiting_time=round(m.max_waiting_time, 2),
               time=round(time.time() - t0, 1))
    inner = getattr(algo, "inner_algorithm", algo)
    res.update({f"st_{k}": v for k, v in getattr(inner, "stats", {}).items()})
    res["converged"] = converged(learned.cl, list(oracle.constraints) + known)
    return res


def write_json(path, row):
    """ Atomic write: a result file exists only when it is complete. """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(row, f)
    os.replace(tmp, path)


def main(cfg, out_dir, solver_workers):
    path = os.path.join(out_dir, cfg["key"] + ".json")
    if os.path.exists(path):
        return
    error_path = os.path.join(out_dir, "_errors", cfg["key"] + ".json")
    t0 = time.time()
    try:
        row = execute(cfg, solver_workers)
    except Exception as e:   # the trace is kept; the run is retried at the next launch
        row = dict(cfg, status="error", error=repr(e), trace=traceback.format_exc()[-3000:],
                   time=round(time.time() - t0, 1))
        write_json(error_path, row)
        return
    write_json(path, row)
    if os.path.exists(error_path):
        os.remove(error_path)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main(json.loads(sys.argv[1]), sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1)
