"""progress, export and summary on a small fake campaign."""
import gzip
import json
import os

import pandas as pd

from mlquacq.analysis import export, progress, summary
from mlquacq.experiments.plan import make_config


def _fake_results(out_dir):
    """ Results of the five methods on two seeds of Random (quacq framework), plus one off-reference run. """
    rows = []
    for seed in (0, 1):
        for i, m in enumerate(("quacq", "mquacq2", "pquacq", "mlp", "gin")):
            rows.append(dict(make_config("random", m, seed), status="ok", total=100 + 10 * i + seed,
                             converged=True, cpu="cpu A"))
    rows.append(dict(make_config("random", "mlp", 0, k=20), status="ok", total=999, converged=True, cpu="cpu A"))
    for r in rows:
        with open(os.path.join(out_dir, r["key"] + ".json"), "w") as f:
            json.dump(r, f)
    return rows


def test_summary_reference_filter(results_dir):
    _fake_results(results_dir)
    df = summary.load(str(results_dir))
    ref = summary.reference(df, "quacq")
    assert len(ref) == 10 and 999 not in ref.total.values


def test_summary_main(results_dir, capsys):
    _fake_results(results_dir)
    summary.main(str(results_dir))
    out = capsys.readouterr().out
    assert "Without GrowAcq (Table 1)" in out and "random" in out and "130.5" in out   # mean of mlp: 130, 131


def test_export_main(results_dir, capsys):
    rows = _fake_results(results_dir)
    export.main(str(results_dir))
    df = pd.read_csv(os.path.join(results_dir, "all_results.csv"))
    assert len(df) == len(rows)
    with gzip.open(os.path.join(results_dir, "all_results.json.gz"), "rt") as f:
        assert len(json.load(f)["results"]) == len(rows)
    out = capsys.readouterr().out
    assert f"{len(rows)} results out of 20160 planned" in out and "Not complete yet" in out


def test_summary_from_csv(results_dir, capsys):
    _fake_results(results_dir)
    export.main(str(results_dir))
    capsys.readouterr()
    summary.main(os.path.join(results_dir, "all_results.csv"))
    assert "Without GrowAcq (Table 1)" in capsys.readouterr().out


def test_progress_main(results_dir, capsys):
    _fake_results(results_dir)
    progress.main(str(results_dir))
    out = capsys.readouterr().out
    assert out.startswith("11 / 20160 runs done") and "main" in out
