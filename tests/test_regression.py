"""Paper-fidelity regression (skipped unless SHED_REGRESSION_DATA points at SHTRAG's data/).

For the full report use: python tests/regression.py --per-dataset 15
"""
import os

import pytest

pytestmark = pytest.mark.regression

if not os.environ.get("SHED_REGRESSION_DATA"):
    pytest.skip("SHED_REGRESSION_DATA not set", allow_module_level=True)

import regression as R  # noqa: E402

OK = {"pass", "skip", "legacy-pass", "color-drift"}


def _cases():
    root = R.data_root()
    for ds in R.RAND:
        rindex = R.rand_index(root, ds)
        for name in R.sample_docs(root, ds, 2, rindex, seed=0):
            yield ds, name


@pytest.mark.parametrize("dataset,name", list(_cases()))
def test_matches_paper_outputs(dataset, name):
    root = R.data_root()
    results = list(R.check_doc(root, dataset, name, R.rand_index(root, dataset)))
    bad = [(c, s, d) for c, s, d in results if s not in OK]
    assert not bad, bad


def test_etsi_outline_matches_get_toc():
    bad = [(s, d) for s, st, d in R.check_etsi(R.data_root(), 5) if st != "pass"]
    assert not bad, bad
