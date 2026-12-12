"""Shared fixtures of the test suite."""
import warnings

import pytest


@pytest.fixture(autouse=True)
def _quiet():
    warnings.filterwarnings("ignore")


@pytest.fixture
def results_dir(tmp_path):
    """ An empty results directory. """
    d = tmp_path / "results"
    d.mkdir()
    return d
