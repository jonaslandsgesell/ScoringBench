"""Brooks & Gelman (1998) multivariate potential scale reduction factor (MPSRF) for predictive draws.

The draws of each test case are i.i.d., so a random partition into ``N_GROUPS`` groups plays the
role of Brooks & Gelman's ``m`` parallel chains, and no burn-in is discarded.

Brooks, S. P. & Gelman, A. (1998). General methods for monitoring convergence of iterative
simulations. Journal of Computational and Graphical Statistics, 7(4), 434-455, Section 4.1.
"""

from __future__ import annotations

import logging
import os
from typing import Callable

import numpy as np
from scipy.linalg import eigh

# Vehtari et al. (2021, arXiv:1903.08008, Sec. 2) "recommend running at least four chains by default".
N_GROUPS: int = 4
# Threshold on sqrt(R^p), the square-root scale on which R thresholds are stated.  Gelman et al. (2004,
# Bayesian Data Analysis, 2nd ed.): "for most examples, values below 1.1 are acceptable, but for a final
# analysis in a critical problem, a higher level of precision may be required."  To ensure convergence we
# take the stricter 1.01.
# R^p is a variance ratio, so this is R^p < 1.0201.
EPSILON: float = 1.01
# The diagnostic is a summary over test cases, so a subsample of them suffices.
MAX_INSTANCES: int = 512
MAX_SAMPLES: int = 40_000
BATCH_SIZE: int = 500
SEED: int = 42

# Not in the paper, which calls the MPSRF incalculable for singular W: a ridge on an
# ill-conditioned W (e.g. a coordinate with tied draws) keeps the top-up running.
_RIDGE = 1e-8
_COND_THRESHOLD = 1e12

CAP_LOG_FILE: str = os.environ.get("SCORINGBENCH_CONV_LOG", "convergence_cap.log")


def mpsrf(chains: np.ndarray) -> float:
    """Brooks & Gelman (1998), Sec. 4.1: ``R^p = (n-1)/n + (m+1)/m * lambda_1``.

    ``chains`` is ``(m, n, p)``.  ``lambda_1`` is the largest eigenvalue of ``W^{-1} B/n`` with
    ``W = 1/(m(n-1)) sum_j sum_t (psi_jt - psi_j.)(psi_jt - psi_j.)^T`` and
    ``B/n = 1/(m-1) sum_j (psi_j. - psi_..)(psi_j. - psi_..)^T``.  By their Lemma 2 this equals
    ``max_a a^T V a / a^T W a`` (Eq. 4.1) with ``V = (n-1)/n W + (1 + 1/m) B/n``.
    """
    chains = np.asarray(chains, dtype=np.float64)
    if chains.ndim != 3:
        raise ValueError(f"chains must be 3-D (m, n, p); got shape {chains.shape}")
    m, n, p = chains.shape
    if m < 2 or n < 2:
        raise ValueError(f"need m >= 2 chains of n >= 2 draws; got m={m}, n={n}")
    if not np.all(np.isfinite(chains)):
        raise ValueError("chains contain non-finite values")

    chain_means = chains.mean(axis=1)                                   # psi_j.
    centered = chains - chain_means[:, None, :]
    W = np.einsum("jtk,jtl->kl", centered, centered) / (m * (n - 1))
    mean_dev = chain_means - chain_means.mean(axis=0)                   # psi_j. - psi_..
    B_over_n = mean_dev.T @ mean_dev / (m - 1)
    if np.linalg.cond(W) > _COND_THRESHOLD:
        W = W + _RIDGE * np.eye(p)
    lambda_1 = eigh(B_over_n, W, eigvals_only=True)[-1]
    return float((n - 1) / n + (m + 1) / m * lambda_1)


def max_mpsrf(samples: np.ndarray, rng: np.random.Generator) -> float:
    """Largest :func:`mpsrf` over (at most ``MAX_INSTANCES``) test cases of ``samples`` ``(n_test, M[, p])``."""
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim == 2:
        samples = samples[:, :, None]
    n_test, M, p = samples.shape
    n_per = M // N_GROUPS
    rows = np.arange(n_test)
    if n_test > MAX_INSTANCES:
        rows = rng.choice(n_test, size=MAX_INSTANCES, replace=False)
    return max(
        mpsrf(samples[i, rng.permutation(M)[:N_GROUPS * n_per]].reshape(N_GROUPS, n_per, p))
        for i in rows
    )


def top_up(samples: np.ndarray, draw: Callable[[int], np.ndarray], name: str) -> np.ndarray:
    """Append ``draw(BATCH_SIZE)`` along axis 1 until ``sqrt(max_mpsrf) < EPSILON``; log if another batch would exceed ``MAX_SAMPLES``."""
    rng = np.random.default_rng(SEED)
    while (root := np.sqrt(max_mpsrf(samples, rng))) >= EPSILON:
        if samples.shape[1] + BATCH_SIZE > MAX_SAMPLES:
            _cap_logger().warning(
                "sample cap hit: model=%s n_samples=%d sqrt(max_mpsrf)=%.4f epsilon=%.3f (not converged)",
                name, samples.shape[1], root, EPSILON,
            )
            break
        samples = np.concatenate([samples, np.asarray(draw(BATCH_SIZE), dtype=np.float64)], axis=1)
    return samples


def _cap_logger() -> logging.Logger:
    logger = logging.getLogger("scoringbench.convergence")
    path = os.path.abspath(CAP_LOG_FILE)
    if not any(getattr(h, "baseFilename", None) == path for h in logger.handlers):
        handler = logging.FileHandler(path)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger
