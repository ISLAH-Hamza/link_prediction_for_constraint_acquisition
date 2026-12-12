"""Plan of the campaign: keys, merging of shared runs, size and order."""
import collections

import pytest

from mlquacq.experiments.plan import MAIN_BENCHES, METHODS, make_config, make_plan, run_cost


def test_key_format_is_stable():
    # the key is the result file name: changing it would break the resume of an existing campaign
    assert make_config("zebra", "mlp", 0)["key"] == \
        "quacq__zebra__mlp__alpha-4__cost_aware-True__drop-__k-10__oracle-strict__sym_arcs-True__tau-0.7__s0"
    assert make_config("rlfap", "gin", 3, framework="growacq_guided", drop=("identity", "degree"))["key"] == \
        ("growacq_guided__rlfap__gin__alpha-4__cost_aware-True__drop-degree+identity__k-10__num_layers-2"
         "__oracle-strict__sym_arcs-True__tau-0.7__s3")
    assert make_config("jigsaw6", "quacq", 1)["key"] == "quacq__jigsaw6__quacq__oracle-strict__s1"


@pytest.mark.parametrize("method, present, absent", [
    ("quacq", set(), {"alpha", "k", "tau", "drop", "num_layers"}),
    ("mquacq2", set(), {"alpha", "k", "tau", "drop", "num_layers"}),
    ("pquacq", {"alpha"}, {"k", "tau", "drop", "num_layers"}),
    ("mlp", {"alpha", "k", "tau", "drop", "cost_aware", "sym_arcs"}, {"num_layers"}),
    ("gin", {"alpha", "k", "tau", "drop", "cost_aware", "sym_arcs", "num_layers"}, set()),
])
def test_config_keeps_only_used_parameters(method, present, absent):
    cfg = make_config("zebra", method, 0, alpha=2, num_layers=3)
    assert present <= set(cfg)
    assert not absent & set(cfg)


def test_unused_parameter_does_not_change_key():
    assert make_config("zebra", "quacq", 0, alpha=1)["key"] == make_config("zebra", "quacq", 0, alpha=5)["key"]


def test_full_plan_size_and_uniqueness():
    plan = make_plan()
    keys = [c["key"] for c in plan]
    assert len(plan) == 20160
    assert len(set(keys)) == len(keys)
    assert collections.Counter(c["bench"] for c in plan) == {b: 2520 for b in MAIN_BENCHES}


def test_plan_is_sorted_longest_first():
    costs = [c["cost"] for c in make_plan(benches=("zebra", "phased_large"), seeds=(0,))]
    assert costs == sorted(costs, reverse=True)


def test_shared_run_is_merged_with_all_its_blocks():
    plan = make_plan(benches=("zebra",), seeds=(0,))
    ref = make_config("zebra", "mlp", 0)["key"]
    (cfg,) = [c for c in plan if c["key"] == ref]
    assert cfg["blocks"] == ["alpha", "features", "k", "main", "new", "tau"]


def test_blocks_filter_and_seeds():
    plan = make_plan(benches=("random",), seeds=(0, 1), blocks=("main",))
    assert len(plan) == 2 * len(METHODS)
    assert all(c["blocks"] == ["main"] for c in plan)
    assert {c["seed"] for c in plan} == {0, 1}


def test_seeds_by_bench():
    plan = make_plan(benches=("random", "zebra"), seeds=(0,), seeds_by_bench={"zebra": (5, 6)}, blocks=("main",))
    assert {c["seed"] for c in plan if c["bench"] == "zebra"} == {5, 6}
    assert {c["seed"] for c in plan if c["bench"] == "random"} == {0}


def test_quick_test_plan_has_15_runs():
    assert len(make_plan(benches=("random",), seeds=(0,), blocks=("main", "growacq"))) == 15


def test_run_cost():
    bench_cost, method_cost = {"zebra": 2.0}, {"gin": 3.0}
    assert run_cost(make_config("zebra", "gin", 0), bench_cost, method_cost) == 6.0
    assert run_cost(make_config("zebra", "gin", 0, framework="growacq_plain"), bench_cost, method_cost) == 9.0
    assert run_cost(make_config("murder", "quacq", 0), bench_cost, method_cost) == 1.0
