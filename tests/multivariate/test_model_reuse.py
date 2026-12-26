"""The TabPFN and TabICL samplers build their network once, with unchanged predictions."""

from __future__ import annotations

import numpy as np
import pytest

from scoringbench.multivariate.wrappers.tabicl_sampler import TabICLSampler
from scoringbench.multivariate.wrappers.tabpfn_sampler import TabPFNSampler


def _data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3))
    return X, X[:, :2] + rng.normal(size=(40, 2)), rng.normal(size=(9, 3))


def test_tabicl_fits_share_one_network_with_identical_quantiles():
    tabicl = pytest.importorskip("tabicl")
    X, Y, X_test = _data()
    kwargs = {"device": "cpu", "random_state": 0}
    samplers = [TabICLSampler(**kwargs).fit(X, y) for y in Y.T]
    assert samplers[0]._model.model_ is samplers[1]._model.model_
    for sampler, y in zip(samplers, Y.T):
        fresh = tabicl.TabICLRegressor(**kwargs).fit(X, y)
        assert fresh.model_ is not sampler._model.model_
        expected = fresh.predict(X_test, output_type="quantiles", alphas=sampler._alphas.tolist())
        np.testing.assert_array_equal(sampler._predictive_quantiles(X_test), np.sort(expected, axis=1))


def test_tabicl_settings_that_differ_do_not_share():
    pytest.importorskip("tabicl")
    X, Y, _ = _data()
    a = TabICLSampler(device="cpu", random_state=0).fit(X, Y[:, 0])
    b = TabICLSampler(device="cpu", random_state=1).fit(X, Y[:, 0])
    assert a._model.model_ is not b._model.model_


def test_tabpfn_fits_share_one_network_with_identical_bars(monkeypatch):
    pytest.importorskip("tabpfn")
    X, Y, X_test = _data()
    kwargs = {"device": "cpu", "random_state": 0, "n_estimators": 2}
    shared = [TabPFNSampler(**kwargs).fit(X, y) for y in Y.T]
    assert shared[0]._model.models_[0] is shared[1]._model.models_[0]
    monkeypatch.setenv("TABPFN_MODEL_CACHE_SIZE", "0")
    for sampler, y in zip(shared, Y.T):
        fresh = TabPFNSampler(**kwargs).fit(X, y)
        assert fresh._model.models_[0] is not sampler._model.models_[0]
        np.testing.assert_array_equal(sampler._predictive_bars(X_test)[1], fresh._predictive_bars(X_test)[1])
