"""``mpsrf`` against Brooks & Gelman (1998), Sec. 4.1, and against three reference implementations.

None of the references computes exactly R^p = (n-1)/n + (m+1)/m * lambda_1(W^{-1} B/n):
monte-library replaces (n-1)/n by (d-1)/d and drops the 1/n, coda uses (1 + 1/p) for (m+1)/m,
and both return the square root; TFP is univariate.  Each test states the identity that maps
the reference onto the paper's formula.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest
from scipy.linalg import eigh

from scoringbench.common import convergence
from scoringbench.common.convergence import mpsrf


def _chains(seed: int, m: int, n: int, p: int, shift: float) -> np.ndarray:
    """``(m, n, p)`` correlated Gaussian draws; ``shift`` offsets each chain's mean."""
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(0.5 * np.ones((p, p)) + 0.5 * np.eye(p))
    return rng.normal(size=(m, n, p)) @ L.T + shift * rng.normal(size=(m, 1, p))


CASES = [(0, 4, 50, 3, 0.3), (1, 4, 2000, 5, 0.0), (2, 3, 10, 2, 1.0), (3, 8, 100, 4, 0.05), (4, 4, 30, 10, 0.2)]


@pytest.mark.parametrize("seed,m,n,p,shift", CASES)
def test_matches_definition_as_maximum_over_directions(seed, m, n, p, shift):
    # Brooks & Gelman (1998), Sec. 4.1: R^p = max_a (a^T V a) / (a^T W a).
    x = _chains(seed, m, n, p, shift)
    means = x.mean(axis=1)
    W = sum(np.cov(x[j], rowvar=False) for j in range(m)) / m
    B_over_n = np.cov(means, rowvar=False)
    V = (n - 1) / n * W + (1 + 1 / m) * B_over_n
    expected = eigh(V, W, eigvals_only=True)[-1]
    assert mpsrf(x) == pytest.approx(expected, rel=1e-10)
    a = np.random.default_rng(seed).normal(size=(1000, p))
    ratios = np.einsum("ik,kl,il->i", a, V, a) / np.einsum("ik,kl,il->i", a, W, a)
    assert ratios.max() <= mpsrf(x) * (1 + 1e-12)


def _monte_multivariate_gelman_rubin(chains):
    # Verbatim from monte-library 0.2.0, monte/convergence_checks.py (MIT License, (c) 2022 Dragan).
    m, n, d = chains.shape

    within = np.zeros((d, d))
    for i in range(m):
        within += np.cov(chains[i], rowvar=False)
    within /= m

    chain_means = np.mean(chains, axis=1)
    overall_mean = np.mean(chain_means, axis=0)
    between = np.zeros((d, d))
    for i in range(m):
        mean_diff = (chain_means[i] - overall_mean).reshape(-1, 1)
        between += mean_diff @ mean_diff.T
    between *= n / (m - 1)

    eigenvalues = np.linalg.eigvals(np.matmul(np.linalg.inv(within), between))
    lambda_max = np.max(eigenvalues)

    # Compute the Multivariate Potential Scale Reduction Factor
    multivariate_r_hat = np.sqrt((d - 1) / d + (m + 1) / m * lambda_max)

    return multivariate_r_hat


@pytest.mark.parametrize("seed,m,n,p,shift", CASES)
def test_matches_monte_library(seed, m, n, p, shift):
    # monte returns sqrt((d-1)/d + (m+1)/m * lambda_1(W^{-1} B)) and lambda_1(W^{-1} B) = n * lambda_1(W^{-1} B/n).
    x = _chains(seed, m, n, p, shift)
    monte_sq = float(np.real(_monte_multivariate_gelman_rubin(x))) ** 2
    expected = (n - 1) / n + (monte_sq - (p - 1) / p) / n
    assert mpsrf(x) == pytest.approx(expected, rel=1e-10)


def _coda_mpsrf(chains: np.ndarray) -> float:
    """Port of coda ``gelman.diag`` (R/gelman.R), multivariate branch, with autoburnin = FALSE."""
    Nchain, Niter, Nvar = chains.shape
    S2 = np.stack([np.cov(chains[j], rowvar=False) for j in range(Nchain)], axis=-1)  # var(x[[j]])
    W = S2.mean(axis=-1)
    xbar = chains.mean(axis=1).T                                                    # (Nvar, Nchain)
    B = Niter * np.cov(xbar)                                                        # Niter * var(t(xbar))
    CW = np.linalg.cholesky(W).T                                                    # R's chol is upper
    inner = np.linalg.solve(CW.T, B)                                                # backsolve(CW, B, transpose=TRUE)
    emax = np.linalg.eigvalsh(np.linalg.solve(CW.T, inner.T))[-1]
    return float(np.sqrt((1 - 1 / Niter) + (1 + 1 / Nvar) * emax / Niter))


@pytest.mark.parametrize("seed,n,shift", [(0, 50, 0.3), (1, 2000, 0.0), (2, 10, 1.0)])
def test_matches_coda_when_p_equals_m(seed, n, shift):
    # coda uses (1 + 1/Nvar) where the paper has (m + 1)/m; with Nvar = Nchain they agree up to the square root.
    x = _chains(seed, 4, n, 4, shift)
    assert mpsrf(x) == pytest.approx(_coda_mpsrf(x) ** 2, rel=1e-10)


# Values of tfp.substrates.numpy.mcmc.potential_scale_reduction(x.T, independent_chain_ndims=1),
# tensorflow-probability 0.25.0, for x = rng.normal(size=(m, n)) + shift * rng.normal(size=(m, 1)).
TFP_VALUES = [
    (0, 4, 50, 0.3, 1.050098003777424),
    (1, 4, 2000, 0.0, 0.9995673795776034),
    (2, 3, 10, 1.0, 1.1962360002740708),
    (3, 8, 100, 0.05, 1.006013364771715),
]


@pytest.mark.parametrize("seed,m,n,shift,value", TFP_VALUES)
def test_univariate_matches_tensorflow_probability(seed, m, n, shift, value):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(m, n)) + shift * rng.normal(size=(m, 1))
    assert mpsrf(x[:, :, None]) == pytest.approx(value, rel=1e-10)


@pytest.mark.parametrize("seed,m,n,p,shift", CASES)
def test_bounds_univariate_psrfs_lemma_3(seed, m, n, p, shift):
    # Brooks & Gelman (1998), Lemma 3: R^p >= max_k R(k), the univariate PSRF of coordinate k.
    x = _chains(seed, m, n, p, shift)
    univariate = [mpsrf(x[:, :, k:k + 1]) for k in range(p)]
    assert max(univariate) <= mpsrf(x) * (1 + 1e-12)


def test_singular_W_is_regularized():
    # The paper calls R^p incalculable for singular W; the ridge keeps it finite, e.g. for a constant coordinate.
    x = _chains(6, 4, 50, 3, 0.0)
    x[:, :, 2] = 1.0
    assert np.isfinite(mpsrf(x))


def test_detects_shifted_chain():
    x = _chains(5, 4, 1000, 3, 0.0)
    assert mpsrf(x) < 1.01
    x[0, :, 2] += 1.0
    assert mpsrf(x) > 1.2


@pytest.mark.parametrize("chains,match", [
    (np.ones((4, 10)), "3-D"),
    (np.ones((1, 10, 2)), "m >= 2"),
    (np.ones((4, 1, 2)), "n >= 2"),
    (np.full((4, 10, 2), np.nan), "non-finite"),
])
def test_invalid_input_raises(chains, match):
    with pytest.raises(ValueError, match=match):
        mpsrf(chains)


def test_top_up_stops_below_epsilon(monkeypatch):
    # EPSILON = 1.01 bounds sqrt(R^p), so R^p = 1.021 continues and R^p = 1.019 stops.
    values = iter([1.5, 1.021, 1.019])
    monkeypatch.setattr(convergence, "max_mpsrf", lambda samples, rng: next(values))
    out = convergence.top_up(np.zeros((3, 40)), lambda n: np.ones((3, n)), "toy")
    assert out.shape == (3, 40 + 2 * convergence.BATCH_SIZE)


def test_top_up_logs_cap(monkeypatch, tmp_path):
    monkeypatch.setattr(convergence, "max_mpsrf", lambda samples, rng: 2.0)
    monkeypatch.setattr(convergence, "MAX_SAMPLES", 1000)
    monkeypatch.setattr(convergence, "CAP_LOG_FILE", str(tmp_path / "cap.log"))
    out = convergence.top_up(np.zeros((3, 40)), lambda n: np.ones((3, n)), "toy")
    # 540 + 500 would exceed MAX_SAMPLES = 1000.
    assert out.shape[1] == 540
    for h in logging.getLogger("scoringbench.convergence").handlers:
        h.flush()
    assert "sample cap hit: model=toy" in (tmp_path / "cap.log").read_text()
