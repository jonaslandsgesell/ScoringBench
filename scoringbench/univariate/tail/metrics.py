"""Tail scoring rules on a :class:`DistributionPrediction`, one value per test row.

All rules are proper and are computed on every test row, never only on the rows above the threshold:
scoring only the exceedances is improper (the forecaster's dilemma, Lerch et al. 2017).

* ``twcrps``: threshold-weighted CRPS with weight 1{z > u} (Gneiting & Ranjan 2011),
  ``∫_u^∞ (F(z) - 1{y <= z})^2 dz``. Read off the NATIVE view, like ``crps``: it only needs the CDF.
* ``twcrps_smooth``: the same with the smooth weight Φ((z - u)/σ) (Lerch et al. 2017, §2.4), exact.
* ``fz0``: FZ0 score of (VaR, ES) at level tau (Fissler & Ziegel 2016; Patton, Ziegel & Chen 2019),
  on y + c, where the shift c > 0 comes from the training targets so that ES + c > 0.

On the predicted mean only (:func:`mean_scores`):

* ``tweedie_p<p>``: Tweedie deviance, a Bregman score and so strictly consistent for the mean (Gneiting 2011).
* ``one_minus_gini`` and ``one_minus_cpa``: rank diagnostics, NOT scoring functions; a monotone transform of
  the mean leaves them unchanged, so they ignore calibration (Wüthrich 2023). Stored as 1 - value, so lower is
  better, like every other column.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy import stats
from scipy.special import ndtr
from scipy.stats import rankdata

from ..metrics import compute_crts, pad_to_common_grid


from ..wrappers import DistributionPrediction

FZ0_TAU = 0.99


def _grid(edges: np.ndarray, probas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-row edges (n, B+1) and CDF at the edges (n, B+1), mass normalised to 1."""
    p = np.asarray(probas, dtype=np.float64)
    p = p / p.sum(axis=1, keepdims=True)
    e = np.broadcast_to(np.asarray(edges, dtype=np.float64), (p.shape[0], p.shape[1] + 1))
    c = np.concatenate([np.zeros((p.shape[0], 1)), np.cumsum(p, axis=1)], axis=1)
    c[:, -1] = 1.0
    return e, c


def _cdf(e: np.ndarray, c: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(k, F(x)) for a piecewise-linear CDF with atoms at repeated edges; k = number of edges <= x."""
    rows = np.arange(len(x))
    k = (e <= x[:, None]).sum(axis=1)
    j = np.clip(k - 1, 0, e.shape[1] - 2)
    a, b = e[rows, j], e[rows, j + 1]
    ca, cb = c[rows, j], c[rows, j + 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(b > a, (x - a) / (b - a), 1.0)
    F = np.where(k == 0, 0.0, np.where(k >= e.shape[1], 1.0, ca + (cb - ca) * frac))
    return k, F


def _int_F2_below(e: np.ndarray, c: np.ndarray, x: np.ndarray) -> np.ndarray:
    """∫_{-∞}^x F(z)^2 dz."""
    rows = np.arange(len(x))
    w = np.diff(e, axis=1)
    full = w * (c[:, :-1] ** 2 + c[:, :-1] * c[:, 1:] + c[:, 1:] ** 2) / 3
    cum = np.concatenate([np.zeros((len(x), 1)), np.cumsum(full, axis=1)], axis=1)
    k, F = _cdf(e, c, x)
    j = np.clip(k - 1, 0, e.shape[1] - 1)
    left, cl = e[rows, j], c[rows, j]
    part = cum[rows, j] + (x - left) * (cl ** 2 + cl * F + F ** 2) / 3
    return np.where(k == 0, 0.0, part)


def _int_1mF2_above(e: np.ndarray, c: np.ndarray, x: np.ndarray) -> np.ndarray:
    """∫_x^∞ (1 - F(z))^2 dz."""
    rows = np.arange(len(x))
    d = 1.0 - c
    w = np.diff(e, axis=1)
    full = w * (d[:, :-1] ** 2 + d[:, :-1] * d[:, 1:] + d[:, 1:] ** 2) / 3
    tail = np.concatenate([np.cumsum(full[:, ::-1], axis=1)[:, ::-1], np.zeros((len(x), 1))], axis=1)
    k, F = _cdf(e, c, x)
    j = np.clip(k, 0, e.shape[1] - 1)   # first edge > x
    right, dr = e[rows, j], d[rows, j]
    dx = 1.0 - F
    part = tail[rows, j] + (right - x) * (dx ** 2 + dx * dr + dr ** 2) / 3
    return np.where(k >= e.shape[1], 0.0, part)


def twcrps(edges, probas, y: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Per-row ∫_u^∞ (F(z) - 1{y <= z})^2 dz; u = -inf gives the CRPS."""
    e, c = _grid(edges, probas)
    y = np.asarray(y, dtype=np.float64)
    u = np.broadcast_to(np.asarray(u, dtype=np.float64), y.shape)
    m = np.maximum(u, y)
    below_u = np.where(np.isfinite(u), _int_F2_below(e, c, np.where(np.isfinite(u), u, 0.0)), 0.0)
    return _int_F2_below(e, c, m) - below_u + _int_1mF2_above(e, c, m)


def _phi(t: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * t * t) / np.sqrt(2 * np.pi)


def _weighted_quadratic(P, Q, t1, t2) -> np.ndarray:
    """∫_{t1}^{t2} (P + Q t)^2 Φ(t) dt, from the antiderivatives of t^k Φ(t), k = 0, 1, 2."""
    def anti(t):
        with np.errstate(invalid="ignore"):
            F, f = ndtr(t), _phi(t)
            a0 = np.where(np.isneginf(t), 0.0, t * F + f)
            a1 = np.where(np.isneginf(t), 0.0, ((t * t - 1) * F + t * f) / 2)
            a2 = np.where(np.isneginf(t), 0.0, (t ** 3 * F + (t * t + 2) * f) / 3)
        return a0, a1, a2
    b0, b1, b2 = anti(t2)
    a0, a1, a2 = anti(t1)
    return P * P * (b0 - a0) + 2 * P * Q * (b1 - a1) + Q * Q * (b2 - a2)


_T_CUT = 8.0                                         # Φ(-8) and 1 - Φ(8) are below 1e-15
_GL_X, _GL_W = np.polynomial.legendre.leggauss(8)


def twcrps_smooth(edges, probas, y: np.ndarray, u: np.ndarray, sigma: float) -> np.ndarray:
    """Per-row ∫ (F(z) - 1{y <= z})^2 Φ((z - u)/σ) dz on the piecewise-linear CDF.

    Above u + 8σ the weight is 1 and the indicator twCRPS is exact; below u - 8σ the weight is dropped.
    In between, a piece where F(z) - 1{y <= z} = G + Q t, t = (z - u)/σ, is integrated in closed form
    when |Q| <= 1 and by 8-point Gauss-Legendre otherwise: the closed form cancels badly for steep
    pieces, and a steep piece is short (|Q| Δt <= 1).
    """
    e, c = _grid(edges, probas)
    y = np.asarray(y, dtype=np.float64)
    u = np.broadcast_to(np.asarray(u, dtype=np.float64), y.shape)
    lo_z, hi_z = (u - _T_CUT * sigma)[:, None], (u + _T_CUT * sigma)[:, None]
    a, b = e[:, :-1], e[:, 1:]
    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.where(b > a, (c[:, 1:] - c[:, :-1]) / (b - a), 0.0)
    yy = y[:, None]
    # Pieces (z1, z2, F(z1) - 1{y <= z}, slope): the two parts of each bin split at y, and the two
    # stretches outside the grid between the grid and y, where the integrand is 1.
    z1 = [a, np.clip(yy, a, b), np.minimum(yy, e[:, :1]), e[:, -1:]]
    z2 = [np.clip(yy, a, b), b, e[:, :1], np.maximum(yy, e[:, -1:])]
    G = [c[:, :-1], c[:, :-1] + s * (np.clip(yy, a, b) - a) - 1.0, np.ones_like(yy), np.ones_like(yy)]
    S = [s, s, np.zeros_like(yy), np.zeros_like(yy)]
    total = twcrps(edges, probas, y, u + _T_CUT * sigma)
    um = u[:, None]
    for z1_, z2_, g0, sl in zip(z1, z2, G, S):
        lo, hi = np.clip(z1_, lo_z, hi_z), np.clip(z2_, lo_z, hi_z)
        g = g0 + sl * (lo - z1_)                     # F(lo) - 1{y <= z} on the piece
        Q = sl * sigma
        t1, t2 = (lo - um) / sigma, (hi - um) / sigma
        flat = np.abs(Q) <= 1
        closed = _weighted_quadratic(g - Q * t1, Q, t1, t2)
        val = np.where(flat, closed, 0.0)
        steep = ~flat & (t2 > t1)
        if steep.any():
            ta, tb, gg, qq = t1[steep], t2[steep], g[steep], Q[steep]
            half = (tb - ta)[:, None] / 2
            tau = half * (_GL_X[None, :] + 1)        # nodes on [0, tb - ta]
            f = (gg[:, None] + qq[:, None] * tau) ** 2 * ndtr(ta[:, None] + tau)
            val[steep] = (half[:, 0] * (f * _GL_W[None, :]).sum(axis=1))
        total = total + sigma * val.sum(axis=1)
    return total


def tail_calibration(edges, probas, y: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-row predicted exceedance probability 1 - F(u), and the excess PIT (F(y) - F(u)) / (1 - F(u)).

    The excess PIT is NaN where y <= u, and 1 where the forecast puts no mass above u (Allen et al. 2025).
    """
    e, c = _grid(edges, probas)
    y = np.asarray(y, dtype=np.float64)
    u = np.broadcast_to(np.asarray(u, dtype=np.float64), y.shape)
    _, Fu = _cdf(e, c, u)
    _, Fy = _cdf(e, c, y)
    sf = 1.0 - Fu
    with np.errstate(invalid="ignore", divide="ignore"):
        pit = np.where(sf > 0, (Fy - Fu) / sf, 1.0)
    return sf, np.where(y > u, np.clip(pit, 0.0, 1.0), np.nan)


def calibration_errors(n_exc: int, expected: float, pit) -> tuple[float, float]:
    """Occurrence error |O - E| / (O + E) = tanh(|log(O / E)| / 2), and the KS distance of the excess PITs.

    O is the number of test rows above u, E the predicted number. Both errors are 0 when calibrated; the
    occurrence error is 1 for a forecast with no mass above u.
    """
    occ = abs(n_exc - expected) / (n_exc + expected) if n_exc + expected > 0 else 0.0
    ks = float(stats.kstest(np.asarray(pit, dtype=float), "uniform").statistic) if len(pit) else float("nan")
    return float(occ), ks


def var_es(edges, probas, tau: float) -> tuple[np.ndarray, np.ndarray]:
    """Per-row VaR (the tau-quantile) and ES (mean of the quantile function above tau)."""
    e, c = _grid(edges, probas)
    rows = np.arange(e.shape[0])
    k = np.argmax(c >= tau, axis=1)           # first edge with F >= tau; k >= 1 since c[:, 0] = 0
    a, b, ca, cb = e[rows, k - 1], e[rows, k], c[rows, k - 1], c[rows, k]
    var = np.where(b > a, a + (tau - ca) / (cb - ca) * (b - a), b)
    mid = 0.5 * (e[:, :-1] + e[:, 1:])
    mass = np.diff(c, axis=1)
    above = np.arange(mass.shape[1])[None, :] >= k[:, None]
    es = ((cb - tau) * 0.5 * (var + b) + (mass * mid * above).sum(axis=1)) / (1 - tau)
    return var, es


def fz0(y: np.ndarray, var: np.ndarray, es: np.ndarray, tau: float, c: float) -> np.ndarray:
    """FZ0 on y + c; NaN for every row if any ES + c <= 0 (the score is undefined there)."""
    y, v, e = y + c, var + c, es + c
    if not (e > 0).all():
        return np.full_like(y, np.nan)
    return (y > v) * (y - v) / ((1 - tau) * e) + v / e + np.log(e) - 1


def fz0_shift(y_train: np.ndarray) -> float:
    """Shift c for FZ0 from the training targets only."""
    return max(0.0, -float(np.min(y_train))) + 0.1 * float(np.std(y_train))


CRTS_ALPHA = 1.01   # closest to the log score of the main track's orders; alpha = 2 is the Brier/CRPS end


def main_track_crts(nat, y: np.ndarray) -> dict[str, np.ndarray]:
    """The main track's ``crts_alpha_1.01`` on the native view, with its padding; the mean repeated per row.

    ``compute_crts`` returns one mean per call; repeating it per row lets the chunk means combine exactly.
    """
    probas = torch.tensor(nat.probas, dtype=torch.float64)
    edges = torch.tensor(nat.bin_edges, dtype=torch.float64)
    mids = torch.tensor(nat.bin_midpoints, dtype=torch.float64)
    yt = torch.tensor(y, dtype=torch.float64)
    probas, edges, _, shared, _, _ = pad_to_common_grid(probas, edges, mids, yt, edges.ndim == 1)
    inner = edges[1:] if shared else edges[:, 1:]
    y_bin = (torch.searchsorted(inner.contiguous(), yt) if shared
             else torch.searchsorted(inner.contiguous(), yt[:, None]).squeeze(1)).clamp(0, probas.shape[1] - 1)
    scores = compute_crts(torch.cumsum(probas, dim=-1), edges, yt, y_bin, shared, alphas=[CRTS_ALPHA])
    return {k: np.full(len(y), v) for k, v in scores.items()}


def tail_scores(dist: DistributionPrediction, y: np.ndarray, thresholds: dict[str, np.ndarray],
                c: float, sigma: float) -> dict[str, np.ndarray]:
    """Per-row scores: twcrps_<u> for every threshold, twcrps_q99_smooth, fz0, crts_alpha_1.01, and crps."""
    nat = dist.native
    out = {f"twcrps_{name}": twcrps(nat.bin_edges, nat.probas, y, u) for name, u in thresholds.items()}
    out.update(main_track_crts(nat, y))
    out["twcrps_q99_smooth"] = twcrps_smooth(nat.bin_edges, nat.probas, y, thresholds["q99"], sigma)
    out["crps"] = twcrps(nat.bin_edges, nat.probas, y, -np.inf)
    var, es = var_es(nat.bin_edges, nat.probas, FZ0_TAU)
    out["fz0"] = fz0(y, var, es, FZ0_TAU, c)
    return out


TWEEDIE_POWERS = (0.0, 1.2, 1.5, 1.8)   # 0 is the squared error; 1 < p < 2 allows y = 0, so zero-inflated targets fit


def tweedie_deviance(y: np.ndarray, mu: np.ndarray, p: float) -> np.ndarray:
    """Unit Tweedie deviance per row, for p = 0 or 1 < p < 2; the latter needs y >= 0 and mu > 0."""
    if p == 0:
        return (y - mu) ** 2
    if not 1 < p < 2:
        raise ValueError(f"power {p}: only 0 and 1 < p < 2 are implemented")
    return 2 * (np.power(y, 2 - p) / ((1 - p) * (2 - p)) - y * np.power(mu, 1 - p) / (1 - p)
                + np.power(mu, 2 - p) / (2 - p))


def _cap_area(y_sorted: np.ndarray) -> float:
    """Area under the empirical CAP (trapezoid rule, steps 1/n) minus 1/2."""
    c = np.concatenate([[0.0], np.cumsum(y_sorted) / y_sorted.sum()])
    return float((c[1:] + c[:-1]).sum() / (2 * len(y_sorted)) - 0.5)


def gini(y: np.ndarray, mu: np.ndarray) -> float:
    """Gini score of the ranking by mu (Brauer & Wuthrich 2025, eq. 3.13), y >= 0.

    Ties in mu take the mean of the best and worst order of y inside the tie (their eq. 3.11).
    1 is the order of y itself, 0 a constant prediction.
    """
    best = _cap_area(y[np.lexsort((-y, -mu))])
    worst = _cap_area(y[np.lexsort((y, -mu))])
    return 0.5 * (best + worst) / _cap_area(np.sort(y)[::-1])


def cpa(y: np.ndarray, mu: np.ndarray) -> float:
    """Coefficient of predictive ability (Gneiting & Walz 2022, Theorem 2), with mid-ranks.

    Equals the AUC for binary y and (Spearman + 1) / 2 without ties.
    """
    cls = rankdata(y, method="dense")
    return 0.5 * (np.cov(cls, rankdata(mu))[0, 1] / np.cov(cls, rankdata(y))[0, 1] + 1)


def mean_scores(y: np.ndarray, mu: np.ndarray, mu_floor: float) -> dict[str, float]:
    """Tweedie deviances, 1 - Gini and 1 - CPA of the predicted mean over all test rows.

    For 1 < p < 2 the mean is floored at ``mu_floor`` > 0, as the deviance needs mu > 0. Those powers and
    the Gini are NaN when a target is negative.
    """
    nonneg = bool(y.min() >= 0)
    out = {}
    for p in TWEEDIE_POWERS:
        ok = p == 0 or nonneg
        out[f"tweedie_p{p:g}"] = (float(tweedie_deviance(y, np.maximum(mu, mu_floor) if p else mu, p).mean())
                                  if ok else float("nan"))
    out["one_minus_gini"] = 1 - gini(y, mu) if nonneg else float("nan")
    out["one_minus_cpa"] = 1 - cpa(y, mu)
    return out
