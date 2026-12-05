"""Bit-identical tests for TabICLSampler batch prediction.

Validates that batching test predictions in TabICLSampler:
1. Yields 100% bit-identical quantiles, samples, CDF values, and quantiles
   compared to unbatched prediction (max absolute difference == 0.0) for the
   batching logic (mock model); the real float32 model is checked to float32
   precision, since batch size changes its BLAS reduction order.
2. Actually chunks requests to ``predict`` into batches <= prediction_batch_size.
3. Preserves the single-entry cache across repeated evaluations.
4. Correctly rejects non-positive batch sizes.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scoringbench.multivariate.wrappers.tabicl_sampler import TabICLSampler
from scoringbench.multivariate.wrappers.baselines import ChainedMultiOutputWrapper


class MockTabICLRegressor:
    """Mock TabICLRegressor tracking batch sizes and supporting layout variants."""

    def __init__(self, layout="array", **kwargs):
        self.layout = layout
        self.batch_sizes: list[int] = []

    def fit(self, X, y):
        return self

    def predict(self, X, *, output_type="quantiles", alphas=None):
        assert output_type == "quantiles"
        X_arr = np.asarray(X)
        self.batch_sizes.append(len(X_arr))
        alphas_arr = np.asarray(alphas)
        # Deterministic synthetic quantile surface: f(x) + alpha
        quantiles = X_arr.sum(axis=1, keepdims=True) + alphas_arr[None, ::-1]

        if self.layout == "dict":
            return {"quantiles": quantiles}
        if self.layout == "list":
            return list(quantiles)
        if self.layout == "transpose":
            return quantiles.T
        return quantiles


@pytest.fixture
def fake_tabicl(monkeypatch):
    """Inject mock TabICL module for fast, self-contained CI execution."""
    monkeypatch.setitem(
        sys.modules,
        "tabicl",
        SimpleNamespace(TabICLRegressor=MockTabICLRegressor),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


@pytest.mark.parametrize("layout", ["array", "dict", "list", "transpose"])
def test_tabicl_batching_bit_identical_mock(fake_tabicl, layout):
    """Verify batched prediction produces bit-identical quantiles to unbatched."""
    features = np.arange(14, dtype=np.float64).reshape(7, 2)
    alphas = np.array([0.05, 0.25, 0.5, 0.75, 0.95])

    # Unbatched (batch_size=100 > 7)
    unbatched = TabICLSampler(alphas=alphas, prediction_batch_size=100, layout=layout)
    q_unbatched = unbatched._predictive_quantiles(features)

    # Batched (chunk size 3 -> batches of [3, 3, 1])
    batched = TabICLSampler(alphas=alphas, prediction_batch_size=3, layout=layout)
    q_batched = batched._predictive_quantiles(features)

    # Bit-identical check
    np.testing.assert_array_equal(q_batched, q_unbatched)
    assert np.max(np.abs(q_batched - q_unbatched)) == 0.0
    assert batched._model.batch_sizes == [3, 3, 1]

    # Repeated call reuses cache (no new predict calls)
    q_cached = batched._predictive_quantiles(features.copy())
    np.testing.assert_array_equal(q_cached, q_unbatched)
    assert batched._model.batch_sizes == [3, 3, 1]


def test_tabicl_sampling_and_cdf_bit_identical_mock(fake_tabicl):
    """Verify sample, cdf, and quantile methods are bit-identical batched vs unbatched."""
    features = np.arange(20, dtype=np.float64).reshape(10, 2)
    alphas = np.linspace(0.01, 0.99, 50)

    unbatched = TabICLSampler(alphas=alphas, prediction_batch_size=1000)
    batched = TabICLSampler(alphas=alphas, prediction_batch_size=4)

    # sample
    rng1 = np.random.default_rng(12345)
    rng2 = np.random.default_rng(12345)
    samples_unbatched = unbatched.sample(features, n_samples=20, rng=rng1)
    samples_batched = batched.sample(features, n_samples=20, rng=rng2)
    np.testing.assert_array_equal(samples_batched, samples_unbatched)

    # cdf
    y = np.linspace(0, 10, len(features))
    cdf_unbatched = unbatched.cdf(features, y)
    cdf_batched = batched.cdf(features, y)
    np.testing.assert_array_equal(cdf_batched, cdf_unbatched)

    # quantile
    u = np.linspace(0.1, 0.9, len(features))
    q_unbatched = unbatched.quantile(features, u)
    q_batched = batched.quantile(features, u)
    np.testing.assert_array_equal(q_batched, q_unbatched)


@pytest.mark.parametrize("batch_size", [0, -1, -50])
def test_tabicl_rejects_invalid_batch_size(batch_size):
    """Ensure non-positive prediction_batch_size is cleanly rejected."""
    with pytest.raises(ValueError, match="prediction_batch_size"):
        TabICLSampler(prediction_batch_size=batch_size)


def test_chained_tabicl_batching_bit_identical(fake_tabicl):
    """Verify ChainedMultiOutputWrapper emits bit-identical draws with batched sampler."""
    features = np.arange(20, dtype=np.float64).reshape(10, 2)
    targets = features * 0.5 + 0.1

    batched_chain = ChainedMultiOutputWrapper(
        sampler_factory=lambda: TabICLSampler(prediction_batch_size=3),
        n_orders=2, n_draws=12, seed=42,
    ).fit(features, targets)

    unbatched_chain = ChainedMultiOutputWrapper(
        sampler_factory=lambda: TabICLSampler(prediction_batch_size=1000),
        n_orders=2, n_draws=12, seed=42,
    ).fit(features, targets)

    rng_b = np.random.default_rng(999)
    rng_u = np.random.default_rng(999)
    draws_batched = batched_chain._draw(features[:4], 12, rng_b)
    draws_unbatched = unbatched_chain._draw(features[:4], 12, rng_u)

    assert draws_batched.shape == (4, 12, 2)
    np.testing.assert_array_equal(draws_batched, draws_unbatched)
    assert np.max(np.abs(draws_batched - draws_unbatched)) == 0.0


def test_tabicl_real_model_bit_identical():
    """Live verification against real TabICL library if installed (CPU).

    The batching *logic* is checked bit-exactly with the mock above.  The real
    model runs in float32, and a different batch size changes the matmul
    shapes inside its forward pass, so BLAS may reduce in a different order and
    differ in the last bits (~1e-6).  Batching is therefore checked to float32
    precision here, not bitwise.
    """
    tabicl = pytest.importorskip("tabicl")
    from tabicl import TabICLRegressor

    rng = np.random.default_rng(42)
    X_train = rng.normal(size=(50, 4))
    y_train = rng.normal(size=50)
    X_test = rng.normal(size=(25, 4))

    alphas = np.array([0.1, 0.25, 0.5, 0.75, 0.9])

    # Unbatched (batch_size=1000)
    sampler_unbatched = TabICLSampler(alphas=alphas, prediction_batch_size=1000, device="cpu", random_state=42)
    sampler_unbatched.fit(X_train, y_train)
    q_unbatched = sampler_unbatched._predictive_quantiles(X_test)

    # Batched (batch_size=7 -> chunks 7, 7, 7, 4)
    sampler_batched = TabICLSampler(alphas=alphas, prediction_batch_size=7, device="cpu", random_state=42)
    sampler_batched.fit(X_train, y_train)
    q_batched = sampler_batched._predictive_quantiles(X_test)

    # Identical up to float32 rounding of the model's forward pass.
    np.testing.assert_allclose(q_batched, q_unbatched, rtol=1e-5, atol=1e-5)
