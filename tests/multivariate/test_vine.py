"""Tests for the native vine-copula wrapper: mean recovery and sampling contract."""

from __future__ import annotations

import numpy as np
import pytest

from scoringbench.multivariate.wrappers import VineMultiOutputWrapper

pytest.importorskip("pyvinecopulib")

SEED = 0
N_DRAWS = 150


@pytest.fixture(autouse=True)
def _disable_adaptive_topup(monkeypatch):
    from scoringbench.multivariate import config as _cfg

    monkeypatch.setattr(_cfg, "CONV_ENABLED", False)


@pytest.fixture(scope="module")
def linear_data():
    rng = np.random.default_rng(SEED)
    X = rng.normal(size=(600, 3))
    Y = np.stack([2.0 * X[:, 0], -X[:, 1]], axis=1) + 0.05 * rng.normal(size=(600, 2))
    X_test = np.array([[1.0, 0, 0], [0, 1.0, 0], [1.0, -1.0, 0], [-0.5, 0.5, 0]])
    return X, Y, X_test


@pytest.fixture(scope="module")
def model(linear_data):
    X, Y, _ = linear_data
    return VineMultiOutputWrapper(n_draws=N_DRAWS, random_state=SEED).fit(X, Y)


def test_recovers_conditional_mean(model, linear_data):
    X_test = linear_data[2]
    expected = np.stack([2.0 * X_test[:, 0], -X_test[:, 1]], axis=1)
    np.testing.assert_allclose(model.predict(X_test), expected, atol=0.6)


def test_shape_finite_and_reproducible(model, linear_data):
    X_test = linear_data[2]
    first = model.predict_ensemble(X_test).samples
    assert first.shape == (len(X_test), N_DRAWS, 2)
    assert np.isfinite(first).all()
    np.testing.assert_array_equal(first, model.predict_ensemble(X_test).samples)


def test_chunks_give_distinct_draws(model, linear_data, monkeypatch):
    monkeypatch.setattr(model, "SAMPLE_CHUNK", N_DRAWS // 2)
    samples = model.predict_ensemble(linear_data[2]).samples
    assert samples.shape[1] == N_DRAWS
    first, second = np.split(samples, 2, axis=1)
    assert not np.array_equal(first, second)


def test_target_density_is_the_marginal_of_the_joint_vine():
    rng = np.random.default_rng(SEED)
    Y = rng.normal(size=(500, 3)) @ rng.normal(size=(3, 3))
    X = 0.5 * Y[:, :1] + rng.normal(size=(500, 1))
    m = VineMultiOutputWrapper(random_state=SEED).fit(X, Y)
    grid = (np.arange(2000) + 0.5) / 2000
    integrated = [
        float(m._vine.pdf(np.column_stack([np.tile(u, (2000, 1)), grid])).mean())
        for u in m._u_y[:20]
    ]
    np.testing.assert_allclose(np.log(integrated), m._log_c_y[:20], atol=0.05)


def test_constant_discrete_and_out_of_range_features():
    rng = np.random.default_rng(SEED)
    Z = rng.normal(size=(400, 2))
    X = np.column_stack([Z, np.zeros(400), Z[:, 0] > 0, np.round(Z[:, 1])])
    Y = Z + rng.normal(size=(400, 2))
    samples = (
        VineMultiOutputWrapper(n_draws=20, random_state=SEED)
        .fit(X, Y)
        .predict_ensemble(50.0 * X[:10])
        .samples
    )
    assert np.isfinite(samples).all()


def test_registered_as_single_direct_model():
    from scoringbench.multivariate.models import MODELS

    names = [name for name in MODELS if "vine" in name]
    assert names == ["vine_pyvinecopulib_v1_0"]
    assert isinstance(MODELS[names[0]](), VineMultiOutputWrapper)
