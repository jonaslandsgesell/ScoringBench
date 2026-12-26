"""TabPFNSampler builds its CDF grid on TabPFN's device with the numbers of the numpy grid."""

from __future__ import annotations

import numpy as np
import pytest

from scoringbench.multivariate.wrappers.tabpfn_sampler import TabPFNSampler


def _numpy_grid(sampler, X):
    """The grid as built on the CPU: float32 softmax masses, float64 cumsum and running maximum."""
    import torch

    pred = sampler._model.predict(X, output_type="full")
    probas = torch.softmax(torch.as_tensor(pred["logits"]).float(), dim=-1).cpu().numpy()
    probas = (probas / probas.sum(axis=1, keepdims=True)).astype(np.float64)
    cdf = np.clip(np.concatenate([np.zeros((len(probas), 1)), np.cumsum(probas, axis=1)], axis=1), 0.0, 1.0)
    cdf[:, -1] = 1.0
    return pred["criterion"].borders.cpu().numpy().astype(np.float64), np.maximum.accumulate(cdf, axis=1)


def test_tabpfn_grid_and_draws_match_the_numpy_grid():
    pytest.importorskip("tabpfn")
    import torch

    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 3))
    y = np.exp(X[:, 0] + rng.normal(size=60))
    X_test = rng.normal(size=(9, 3))
    sampler = TabPFNSampler(device="cpu", random_state=0, n_estimators=1).fit(X, y)
    edges, cdf = sampler._node_tensors(X_test)
    want_edges, want_cdf = _numpy_grid(sampler, X_test)
    np.testing.assert_array_equal(edges.cpu().numpy(), np.broadcast_to(want_edges, want_cdf.shape))
    np.testing.assert_allclose(cdf.cpu().numpy(), want_cdf, rtol=0, atol=1e-6)
    u = np.random.default_rng(1).random((9, 50))
    as_t = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float64)  # noqa: E731
    want = TabPFNSampler._interp_rows(TabPFNSampler._sanitize_cdf(as_t(want_cdf)),
                                      as_t(np.broadcast_to(want_edges, want_cdf.shape)), as_t(u)).numpy()
    # The float32 row sums differ from numpy's in the last bit; wide tail bars stretch that to 1e-4.
    np.testing.assert_allclose(sampler.quantile_batch(X_test, u), want, rtol=1e-3, atol=1e-6)


def test_tabpfn_bars_cache_skips_large_entries(monkeypatch):
    pytest.importorskip("tabpfn")
    import scoringbench.multivariate.wrappers.tabpfn_sampler as ts

    rng = np.random.default_rng(0)
    X, X_test = rng.normal(size=(40, 2)), rng.normal(size=(5, 2))
    sampler = TabPFNSampler(device="cpu", random_state=0, n_estimators=1).fit(X, X[:, 0])
    sampler._predictive_bars(X_test)
    assert sampler._bars_cache is not None
    monkeypatch.setattr(ts, "_BARS_CACHE_MAX_BYTES", 0)
    sampler._bars_cache = None
    sampler._predictive_bars(X_test)
    assert sampler._bars_cache is None
