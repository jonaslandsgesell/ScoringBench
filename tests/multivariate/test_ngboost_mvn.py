"""Tests for the native NGBoost multivariate-normal wrapper."""

from __future__ import annotations

import numpy as np
import pytest

from scoringbench.multivariate.wrappers import NGBoostMVNMultiOutputWrapper

pytest.importorskip("ngboost")

SEED = 0
N_DRAWS = 150


@pytest.fixture(autouse=True)
def _disable_adaptive_topup(monkeypatch):
    from scoringbench.multivariate import config as _cfg

    monkeypatch.setattr(_cfg, "CONV_ENABLED", False)


@pytest.fixture(scope="module")
def fitted():
    rng = np.random.default_rng(SEED)
    X = rng.normal(size=(600, 3))
    signal = np.stack([2.0 * X[:, 0], -1.0 * X[:, 1], X[:, 2]], axis=1)
    # Correlated noise with unequal scales makes L clearly non-diagonal.
    mix = np.array([[0.3, 0.0, 0.0], [0.25, 0.1, 0.0], [-0.1, 0.1, 0.1]])
    Y = signal + rng.normal(size=signal.shape) @ mix.T
    return NGBoostMVNMultiOutputWrapper(
        n_draws=N_DRAWS, sample_chunk=50, random_state=SEED).fit(X, Y)


X_TEST = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, -1.0, 0.5], [-0.5, 0.5, -1.0]])


def test_recovers_conditional_mean(fitted):
    expected = np.stack([2.0 * X_TEST[:, 0], -1.0 * X_TEST[:, 1], X_TEST[:, 2]], axis=1)
    np.testing.assert_allclose(fitted.predict(X_TEST), expected, atol=0.4)


def test_draws_have_contract_shape_and_are_distinct_across_chunks(fitted):
    samples = fitted.predict_ensemble(X_TEST).samples
    assert samples.shape == (len(X_TEST), N_DRAWS, 3)
    assert np.isfinite(samples).all()
    for row in samples:
        assert len(np.unique(row, axis=0)) == N_DRAWS


def test_sampling_is_reproducible(fitted):
    first = fitted.predict_ensemble(X_TEST).samples
    np.random.seed(999)
    np.testing.assert_array_equal(first, fitted.predict_ensemble(X_TEST).samples)


def test_draws_match_predicted_covariance(fitted):
    """Draws follow (L L^T)^-1, not (L^T L)^-1 or the precision itself."""
    fitted._draw_offset = 0
    draws = fitted._draw_samples(X_TEST, 50_000)
    dist = fitted._model.pred_dist(X_TEST, max_iter=fitted._model.best_val_loss_itr + 1)
    for row, cov in zip(draws, dist.cov):
        np.testing.assert_allclose(np.cov(row.T), cov, atol=0.03 * np.trace(cov))


def test_registered_as_single_direct_model():
    from scoringbench.multivariate.models import MODELS

    assert [k for k in MODELS if "ngboost" in k] == ["ngboost_mvn_v0_7"]
    assert isinstance(MODELS["ngboost_mvn_v0_7"](), NGBoostMVNMultiOutputWrapper)
