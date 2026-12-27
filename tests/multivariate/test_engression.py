"""Tests for the native multivariate Engression wrapper (CPU)."""

from __future__ import annotations

import numpy as np
import pytest

from scoringbench.multivariate.wrappers import EngressionMultiOutputWrapper

torch = pytest.importorskip("torch")
pytest.importorskip("engression")

SEED = 0
N_DRAWS = 150
X_TEST = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, -1.0, 0.0], [-0.5, 0.5, 0.0]])


@pytest.fixture(autouse=True)
def _disable_adaptive_topup(monkeypatch):
    from scoringbench.multivariate import config as _cfg

    monkeypatch.setattr(_cfg, "CONV_ENABLED", False)


def _model(**kw) -> EngressionMultiOutputWrapper:
    return EngressionMultiOutputWrapper(
        **{"n_draws": N_DRAWS, "random_state": SEED, "device": "cpu", **kw})


@pytest.fixture(scope="module")
def data():
    # Three targets on different scales, so a swapped draw/target axis cannot go unnoticed.
    rng = np.random.default_rng(SEED)
    X = rng.normal(size=(600, 3))
    Y = np.stack([2.0 * X[:, 0], -1.0 * X[:, 1], 100.0 + 10.0 * X[:, 0]], axis=1)
    return X, Y + 0.05 * rng.normal(size=Y.shape)


@pytest.fixture(scope="module")
def fitted(data):
    return _model().fit(*data)


def test_recovers_conditional_mean(fitted):
    expected = np.stack(
        [2.0 * X_TEST[:, 0], -1.0 * X_TEST[:, 1], 100.0 + 10.0 * X_TEST[:, 0]], axis=1)
    error = np.abs(fitted.predict_ensemble(X_TEST).mean - expected)
    assert (error < [0.4, 0.2, 2.0]).all(), error


def test_draws_are_finite_and_distinct_across_chunks(fitted, monkeypatch):
    monkeypatch.setattr(fitted, "SAMPLE_CHUNK", N_DRAWS // 3)
    samples = fitted.predict_ensemble(X_TEST).samples
    assert samples.shape == (len(X_TEST), N_DRAWS, 3)
    assert np.isfinite(samples).all()
    assert all(len(np.unique(row, axis=0)) == N_DRAWS for row in samples)


def test_single_draw_shape(fitted):
    assert fitted._draw_samples(X_TEST, 1).shape == (len(X_TEST), 1, 3)


def test_reproducible_and_leaves_global_rng_untouched(data, fitted):
    torch.manual_seed(123)
    state = torch.get_rng_state()
    first = fitted.predict_ensemble(X_TEST).samples
    refit = _model().fit(*data).predict_ensemble(X_TEST).samples
    assert torch.equal(torch.get_rng_state(), state)
    torch.manual_seed(999)
    np.testing.assert_array_equal(first, fitted.predict_ensemble(X_TEST).samples)
    np.testing.assert_allclose(first, refit, rtol=1e-3, atol=1e-3)


def test_constant_feature_is_ignored():
    rng = np.random.default_rng(SEED)
    X = np.c_[rng.normal(size=(300, 2)), np.full(300, 0.1)]
    Y = X[:, :2] + 0.1 * rng.normal(size=(300, 2))
    model = _model(num_epochs=5).fit(X, Y)
    shifted = X[:5] + np.array([0.0, 0.0, 1e6])
    np.testing.assert_array_equal(
        model.predict_ensemble(X[:5]).samples, model.predict_ensemble(shifted).samples)


def test_registered_as_single_direct_model():
    from scoringbench.multivariate.models import MODELS

    assert [k for k in MODELS if "engression" in k] == ["engression_v1_1"]
    assert isinstance(MODELS["engression_v1_1"](), EngressionMultiOutputWrapper)
