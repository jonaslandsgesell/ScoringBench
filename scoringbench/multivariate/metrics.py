"""Purely sample-based multivariate scoring rules.

Every rule is a Monte-Carlo functional of a :class:`MultivariateSamplePrediction`
(an ``(n_test, m, d)`` block of draws) against the observed ``(n_test, d)``
targets.  There is no grid, PMF, CDF, or density anywhere — the draws are the
forecast.

Rules (see the "Preliminary: Multivariate ScoringBench" note)
-------------------------------------------------------------
* **Energy score** ``ES_β(F, y) = E‖Y − y‖^β − ½ E‖Y − Y'‖^β`` with ``β = 1``
    (and a small β family reported as extra columns). Term 2 uses the unbiased
  estimator ``1/(m(m−1)) Σ_{i≠j}`` so the estimate is unbiased for finite m.
* **Average marginal energy score** (diagnostic) — the scalar energy score
  computed independently per dimension (``d = 1`` energy score, ``‖·‖ → |·|``)
  and averaged over the ``d`` marginals, reported at ``β ∈ {0.5, 1, 1.5}``.
  Contrasting it with the joint energy score isolates the marginal contribution
  from the cross-dimension dependence.
* **Variogram score of order p** ``VS_p = Σ_{a,b} w_{ab} (|y_a − y_b|^p − E|Y_a − Y_b|^p)²``
  with ``p = 0.5`` and uniform weights ``w_{ab} = 1``.
* **Dawid–Sebastiani score** ``DSS = (y − μ)ᵀ Σ⁻¹ (y − μ) + log det Σ`` where
  ``μ, Σ`` are the ensemble sample mean and covariance.

Univariate rules with NO multivariate sample-based analogue (and therefore not
reported here): ``dpd_beta_*``, ``pseudospherical_*``, ``cde_loss``,
``crts_alpha_*``, ``pit_ks*`` — all of these are defined through a density/PMF
on a grid, which this package deliberately does not construct.

Output contract
---------------
:func:`compute_metrics` returns a flat ``dict[str, float]`` of *lower-is-better*
numeric metrics plus point metrics (``mean_euclidean_error``, ``rmse``,
``elementwise_mae``).  The
keys are plain numeric columns so ``autorank_leaderboard.py`` treats them all as
ascending (lower = better), exactly like the univariate energy-score columns.
The one exception is the HDR coverage diagnostic ``coverage_{level}``
(:func:`compute_hdr_coverage`), a raw coverage fraction like its univariate
namesake: the leaderboard ranks its absolute error ``|coverage - level/100|``.
"""

from __future__ import annotations

import warnings

import numpy as np
import torch

from .estimators import (
    _compute_device,
    cross_norm_expectation,
    force_precision,
    pairwise_abs_pow_expectation,
    pairwise_norm_expectation,
)
from .prediction import MultivariateSamplePrediction

# Energy-score exponents reported (β = 1 is the classic energy score).
ENERGY_BETAS = [0.5, 1.0, 1.5]
# Variogram orders reported (p = 0.5 is the benchmark default).
VARIOGRAM_ORDERS = [0.5, 1.0]
# Small ridge added to the ensemble covariance before inversion / log-det so the
# Dawid–Sebastiani score stays finite when a marginal is (near-)degenerate.
_DSS_RIDGE = 1e-6
# Nominal HDR coverage levels (%), reported as coverage_{level}. Same grid as the
# univariate central-interval coverage so the leaderboard's coverage-error
# columns (|coverage - nominal| and their mean, ``amce``) apply unchanged.
COVERAGE_LEVELS = (20, 40, 60, 80, 90, 95)
# Seed of the fixed KDE-fit / held-out split of the draws (identical for every
# instance and model, so coverage differences come from the forecasts only).
_HDR_SPLIT_SEED = 0
# Max float64 elements of one HDR distance block (~0.5 GB), bounds peak memory.
_HDR_CHUNK_ELEMS = 64_000_000


def _fmt(x: float) -> str:
    """Format a β/p value for a metric-key suffix (1.0 -> '1.0')."""
    return f"{float(x):g}"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _geometric_median(samples: np.ndarray) -> np.ndarray:
    """Minimize ensemble Euclidean error with modified Weiszfeld iterations."""
    median = np.median(samples, axis=1)
    if samples.shape[-1] == 1:
        return median

    scale = np.median(np.linalg.norm(samples - median[:, None, :], axis=-1), axis=1)
    active = np.arange(samples.shape[0])
    for _ in range(1000):
        offsets = samples[active] - median[active, None, :]
        distances = np.linalg.norm(offsets, axis=-1)
        nonzero = distances > 0.0
        weights = np.divide(1.0, distances, out=np.zeros_like(distances), where=nonzero)
        residual = (offsets * weights[:, :, None]).sum(axis=1)
        residual_norm = np.linalg.norm(residual, axis=1)
        coincident = (~nonzero).sum(axis=1)
        retained = np.maximum(0.0, 1.0 - np.divide(
            coincident, residual_norm, out=np.ones_like(residual_norm),
            where=residual_norm > 0.0,
        ))
        weight_sum = weights.sum(axis=1, keepdims=True)
        step = np.divide(residual, weight_sum, out=np.zeros_like(residual),
                         where=weight_sum > 0.0) * retained[:, None]
        median[active] += step
        converged = np.linalg.norm(step, axis=1) <= 1e-10 * scale[active]
        active = active[~converged]
        if active.size == 0:
            return median

    warnings.warn("Geometric median reached its iteration limit; mean Euclidean error uses the last iterate.",
                  RuntimeWarning, stacklevel=2)
    return median


def compute_metrics(pred: MultivariateSamplePrediction, y_true: np.ndarray) -> dict:
    """All multivariate metrics from a sample prediction.

    Mean Euclidean error uses the conditional geometric median, which minimizes
    the sum of L2 distances to the ensemble draws. RMSE uses the mean, and
    element-wise MAE uses the vector of conditional marginal medians.

    Parameters
    ----------
    pred : MultivariateSamplePrediction
        Draws of shape ``(n_test, m, d)`` and mean ``(n_test, d)``.
    y_true : (n_test, d) array
        Observed target vectors.
    """
    return {
        **compute_point_metrics(pred, y_true),
        **compute_scoring_rules(pred, y_true),
        **compute_hdr_coverage(pred, y_true),
    }


def compute_point_metrics(pred: MultivariateSamplePrediction, y_true: np.ndarray) -> dict:
    """Point losses at the sample forecast's mean and appropriate medians."""
    return {
        "mean_euclidean_error": compute_mean_euclidean_error(y_true, _geometric_median(pred.samples)),
        "rmse": compute_rmse(y_true, pred.mean),
        "elementwise_mae": compute_elementwise_mae(y_true, np.median(pred.samples, axis=1)),
    }


def compute_mean_euclidean_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean L2 distance between observed and predicted target vectors."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.ndim == 1:
        y_true = y_true[:, None]
    if y_pred.ndim == 1:
        y_pred = y_pred[:, None]
    return float(np.linalg.norm(y_true - y_pred, axis=-1).mean())


def compute_elementwise_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute error over instances and coordinates (L1 error / dimension)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.ndim == 1:
        y_true = y_true[:, None]
    if y_pred.ndim == 1:
        y_pred = y_pred[:, None]
    return float(np.abs(y_true - y_pred).mean())


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Square root of the mean squared L2 distance between target vectors."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.ndim == 1:
        y_true = y_true[:, None]
    if y_pred.ndim == 1:
        y_pred = y_pred[:, None]
    squared_errors = np.square(y_true - y_pred).sum(axis=-1)
    return float(np.sqrt(squared_errors.mean()))


@force_precision(torch.float64)
def _energy_scores(samples: torch.Tensor, y: torch.Tensor, betas: list[float]) -> dict:
    """Energy scores, retaining negative sample estimates to preserve unbiasedness."""
    out = {}
    for beta in betas:
        term1 = cross_norm_expectation(samples, y, beta)          # (n_test,)
        term2 = pairwise_norm_expectation(samples, beta)          # (n_test,)
        es = term1 - 0.5 * term2
        out[f"energy_score_beta_{_fmt(beta)}"] = float(es.mean())
    return out


@force_precision(torch.float64)
def _avg_marginal_energy_scores(
    samples: torch.Tensor, y: torch.Tensor, betas: list[float]
) -> dict:
    """Diagnostic: marginal (per-dimension) energy score, averaged over dimensions.

    For each coordinate ``k`` the marginal energy score is the ordinary (scalar)
    energy score ``E|Y_k − y_k|^β − ½ E|Y_k − Y'_k|^β`` — identical to the
    multivariate energy score with ``d = 1`` where ``‖·‖`` collapses to ``|·|``.
    We compute each coordinate independently and average the resulting
    per-instance scores over the ``d`` marginals.

    This ignores cross-dimension dependence entirely (unlike the joint energy
    score), so contrasting it with ``energy_score_beta_*`` isolates how much of
    the multivariate score comes from the marginals versus the dependence
    structure.
    """
    d = samples.shape[-1]
    out = {}
    for beta in betas:
        per_dim = samples.new_zeros(d)
        for k in range(d):
            # Treat coordinate k as a 1-D vector so ||.|| == |.|.
            samples_k = samples[:, :, k:k + 1]                    # (n_test, m, 1)
            y_k = y[:, k:k + 1]                                   # (n_test, 1)
            term1 = cross_norm_expectation(samples_k, y_k, beta)  # (n_test,)
            term2 = pairwise_norm_expectation(samples_k, beta)    # (n_test,)
            es = term1 - 0.5 * term2
            per_dim[k] = es.mean()
        out[f"average_marginal_energy_score_beta_{_fmt(beta)}"] = float(per_dim.mean())
    return out


@force_precision(torch.float64)
def _variogram_scores(samples: torch.Tensor, y: torch.Tensor, orders: list[float]) -> dict:
    """Variogram score for each order p with uniform weights w_{ab}=1."""
    out = {}
    # observed |y_a - y_b|^p : (n_test, d, d)
    y_a = y[:, :, None]
    y_b = y[:, None, :]
    for p in orders:
        observed = (y_a - y_b).abs() ** p                          # (n_test, d, d)
        expected = pairwise_abs_pow_expectation(samples, p)        # (n_test, d, d)
        vs = ((observed - expected) ** 2).sum(dim=(1, 2))          # (n_test,)
        out[f"variogram_score_p_{_fmt(p)}"] = float(vs.mean())
    return out


@force_precision(torch.float64)
def _dawid_sebastiani(samples: torch.Tensor, y: torch.Tensor) -> dict:
    """Dawid–Sebastiani score from ensemble mean μ and covariance Σ.

    ``DSS = (y − μ)ᵀ Σ⁻¹ (y − μ) + log det Σ`` per instance, averaged.
    A small ridge is added to Σ so the inverse and log-det stay finite when a
    coordinate is (near-)degenerate in the ensemble.
    """
    n_test, m, d = samples.shape
    mu = samples.mean(dim=1)                                       # (n_test, d)
    centered = samples - mu[:, None, :]                            # (n_test, m, d)
    # Unbiased sample covariance (divide by m-1).
    cov = torch.einsum("ima,imb->iab", centered, centered) / max(m - 1, 1)
    eye = torch.eye(d, dtype=cov.dtype, device=cov.device)
    cov = cov + _DSS_RIDGE * eye[None, :, :]

    diff = (y - mu)[:, :, None]                                    # (n_test, d, 1)
    sol = torch.linalg.solve(cov, diff)                            # Σ⁻¹ (y-μ)
    quad = (diff * sol).sum(dim=(1, 2))                            # (n_test,)
    logdet = torch.logdet(cov)                                     # (n_test,)
    dss = quad + logdet
    return {"dawid_sebastiani": float(dss.mean())}


def _scoring_rules_on_device(samples_np: np.ndarray, y: np.ndarray, device: torch.device) -> dict:
    """Run every scoring kernel on ``device`` in float64 and return floats."""
    samples = torch.as_tensor(samples_np, dtype=torch.float64, device=device)
    y_t = torch.as_tensor(y, dtype=torch.float64, device=device)

    metrics: dict = {}
    metrics.update(_energy_scores(samples, y_t, ENERGY_BETAS))
    metrics.update(_avg_marginal_energy_scores(samples, y_t, ENERGY_BETAS))
    metrics.update(_variogram_scores(samples, y_t, VARIOGRAM_ORDERS))
    metrics.update(_dawid_sebastiani(samples, y_t))
    return metrics


def compute_scoring_rules(pred: MultivariateSamplePrediction, y_true: np.ndarray) -> dict:
    """Energy, variogram, and Dawid–Sebastiani scores (all lower-is-better).

    Numerically sensitive post-processing — the differences ``term1 − term2`` /
    ``(obs − exp)²`` / the DSS quadratic-form-plus-logdet demand double precision
    — so every kernel runs in **float64**.  The dominant cost is the O(m²)
    energy-score term 2, a batched matmul (see
    :func:`~.estimators.pairwise_norm_expectation`) that is substantially faster
    on CUDA, so the rules run on the GPU when one is available
    (:func:`~.estimators._compute_device`, matching the univariate benchmark).
    All kernels are float64 on either device, so the device only changes speed,
    not the values (up to floating-point associativity).  If a CUDA run runs out
    of memory the computation is retried on the CPU, so results are always
    produced.
    """
    y = np.asarray(y_true, dtype=float)
    if y.ndim == 1:
        y = y[:, None]

    device = _compute_device()
    if device.type != "cuda":
        return _scoring_rules_on_device(pred.samples, y, device)
    try:
        return _scoring_rules_on_device(pred.samples, y, device)
    except torch.cuda.OutOfMemoryError:
        warnings.warn(
            "multivariate scoring ran out of CUDA memory; retrying on CPU.",
            RuntimeWarning, stacklevel=2,
        )
        torch.cuda.empty_cache()
        return _scoring_rules_on_device(pred.samples, y, torch.device("cpu"))


# ---------------------------------------------------------------------------
# Highest-density-region (HDR) central coverage
# ---------------------------------------------------------------------------

def _hdr_split(m: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Fixed random half split of the draw index (same for every instance/model).

    A seeded permutation instead of "first half" keeps the split valid even if a
    model emits its draws in a structured order (e.g. sorted or blocked)."""
    perm = torch.randperm(m, generator=torch.Generator().manual_seed(_HDR_SPLIT_SEED))
    n_fit = m // 2
    return perm[:n_fit], perm[n_fit:]


@force_precision(torch.float64)
def _hdr_coverage(samples: torch.Tensor, y: torch.Tensor, levels=None) -> dict:
    """Split-sample KDE highest-density-region coverage (see compute_hdr_coverage)."""
    levels = COVERAGE_LEVELS if levels is None else levels
    n_test, m, d = samples.shape
    if m < 4:  # a diagnostic must never sink a fold: report it as unavailable
        warnings.warn(f"HDR coverage needs at least 4 draws per instance, got {m}; "
                      "reporting NaN.", RuntimeWarning, stacklevel=3)
        return {f"coverage_{lvl}": float("nan") for lvl in levels}
    fit_idx, cal_idx = _hdr_split(m)
    fit_idx, cal_idx = fit_idx.to(samples.device), cal_idx.to(samples.device)
    n_fit = fit_idx.numel()
    # Scott's rule on standardized data, as sklearn's KernelDensity(bandwidth="scott").
    h = n_fit ** (-1.0 / (d + 4))
    alphas = torch.tensor([1.0 - lvl / 100.0 for lvl in levels],
                          dtype=samples.dtype, device=samples.device)

    covered = torch.zeros(len(levels), dtype=samples.dtype, device=samples.device)
    # Peak memory per chunk ~ chunk * (m/2 + 1) * (m/2) doubles.
    chunk = max(1, int(_HDR_CHUNK_ELEMS // max(1, (m // 2 + 1) * n_fit)))
    for s in range(0, n_test, chunk):
        X = samples[s:s + chunk]                                      # (b, m, d)
        Y = y[s:s + chunk, None, :]                                   # (b, 1, d)
        # Per-instance StandardScaler fitted on the draws only (ddof=0; a
        # constant coordinate gets scale 1, as in sklearn).
        mu = X.mean(dim=1, keepdim=True)
        sd = X.std(dim=1, unbiased=False, keepdim=True)
        sd = torch.where(sd > 0, sd, torch.ones_like(sd))
        Z, Zy = (X - mu) / sd, (Y - mu) / sd
        A = Z[:, fit_idx]                                             # KDE support
        Q = torch.cat([Z[:, cal_idx], Zy], dim=1)                     # held-out + y
        # Gaussian-kernel log density up to an additive constant shared by all
        # query points of an instance (constants cancel in the comparison).
        logf = torch.logsumexp(-0.5 * torch.cdist(Q, A).square() / h ** 2, dim=-1)
        log_cal, log_y = logf[:, :-1], logf[:, -1]
        # y is inside the level-(1-α) HDR iff log f(y) >= α-quantile of log f
        # over the held-out draws (numpy/torch default linear interpolation).
        thr = torch.quantile(log_cal, alphas, dim=1)                  # (L, b)
        covered += (log_y[None, :] >= thr).sum(dim=1).to(samples.dtype)
    return {f"coverage_{lvl}": float(c / n_test) for lvl, c in zip(levels, covered)}


def compute_hdr_coverage(pred: MultivariateSamplePrediction, y_true: np.ndarray) -> dict:
    """Empirical coverage of the predictive highest-density regions (HDRs).

    The multivariate analogue of central-interval coverage, estimated purely from
    the draws. For each test instance (per-instance ``StandardScaler`` on the
    draws, fixed seeded half split of the draws):

    1. fit a Gaussian KDE (Scott bandwidth) on one half of the draws;
    2. evaluate it on the other, held-out half and on the observation ``y``;
    3. the level-τ HDR is ``{x : f̂(x) ≥ t_τ}`` with ``t_τ`` the ``(1-τ)``-quantile
       of ``f̂`` over the held-out draws; ``y`` is covered iff ``f̂(y) ≥ t_τ``.

    ``coverage_{τ}`` is the fraction of test rows covered. Because ``y`` and the
    held-out draws are exchangeable under a calibrated forecast, the coverage is
    nominal (up to the quantile's O(2/m) discreteness) for any dimension and any
    bandwidth — the KDE only shapes the regions, it is never assumed correct.
    HDRs may be disconnected, so multimodal forecasts are handled properly: an
    observation in the empty gap between two predicted modes counts as *outside*.

    Coverage is a calibration diagnostic, not a proper scoring rule: values are
    raw fractions (nominal = τ); the leaderboard ranks ``|coverage_τ - τ|``.
    """
    y = np.asarray(y_true, dtype=float)
    if y.ndim == 1:
        y = y[:, None]

    def _run(device: torch.device) -> dict:
        s = torch.as_tensor(pred.samples, dtype=torch.float64, device=device)
        return _hdr_coverage(s, torch.as_tensor(y, dtype=torch.float64, device=device))

    device = _compute_device()
    if device.type != "cuda":
        return _run(device)
    try:
        return _run(device)
    except torch.cuda.OutOfMemoryError:
        warnings.warn("HDR coverage ran out of CUDA memory; retrying on CPU.",
                      RuntimeWarning, stacklevel=2)
        torch.cuda.empty_cache()
        return _run(torch.device("cpu"))


# Metric keys produced by compute_hdr_coverage.
HDR_COVERAGE_KEYS = tuple(f"coverage_{lvl}" for lvl in COVERAGE_LEVELS)

# Metric keys produced by compute_scoring_rules.
SCORING_RULE_KEYS = (
    *[f"energy_score_beta_{_fmt(b)}" for b in ENERGY_BETAS],
    *[f"average_marginal_energy_score_beta_{_fmt(b)}" for b in ENERGY_BETAS],
    *[f"variogram_score_p_{_fmt(p)}" for p in VARIOGRAM_ORDERS],
    "dawid_sebastiani",
)
