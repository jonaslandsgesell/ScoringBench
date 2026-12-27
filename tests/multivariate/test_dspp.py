"""Contract tests for the multitask Deep Sigma Point Process wrapper."""

from __future__ import annotations

import numpy as np
import pytest

from scoringbench.multivariate.wrappers import DSPPMultiOutputWrapper

pytest.importorskip("gpytorch")

SEED = 0
N_DRAWS = 100


@pytest.fixture(scope="module")
def linear_dgp() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED)
    X = rng.normal(size=(600, 3))
    Y = np.stack([2.0 * X[:, 0], -X[:, 1]], axis=1)
    return X, 10.0 + Y + 0.05 * rng.normal(size=Y.shape)


@pytest.fixture(scope="module")
def model(linear_dgp) -> DSPPMultiOutputWrapper:
    return DSPPMultiOutputWrapper(n_draws=N_DRAWS, random_state=SEED, device="cpu").fit(*linear_dgp)


@pytest.fixture(autouse=True)
def _disable_adaptive_topup(monkeypatch):
    from scoringbench.multivariate import config as _cfg

    monkeypatch.setattr(_cfg, "CONV_ENABLED", False)


def test_recovers_conditional_mean(model):
    X = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, -1.0, 0.0], [-0.5, 0.5, 0.0]])
    expected = 10.0 + np.stack([2.0 * X[:, 0], -X[:, 1]], axis=1)
    np.testing.assert_allclose(model.predict(X), expected, atol=0.4)


def test_shape_and_finiteness(model, linear_dgp):
    X = linear_dgp[0][:7].copy()
    X[0, 0] = np.nan
    samples = model.predict_ensemble(X).samples
    assert samples.shape == (7, N_DRAWS, 2)
    assert np.isfinite(samples).all()


def test_chunks_are_distinct_and_sampling_is_reproducible(model, linear_dgp, monkeypatch):
    monkeypatch.setattr(model, "SAMPLE_CHUNK", N_DRAWS // 4)
    X = linear_dgp[0][:3]
    first = model.predict_ensemble(X).samples
    assert len(np.unique(first[0, :, 0])) == N_DRAWS
    np.testing.assert_array_equal(first, model.predict_ensemble(X).samples)


def test_registered_as_single_direct_model():
    from scoringbench.multivariate.models import MODELS

    assert isinstance(MODELS["dspp_gpytorch_v1"](), DSPPMultiOutputWrapper)
    assert [k for k in MODELS if "dspp" in k] == ["dspp_gpytorch_v1"]
