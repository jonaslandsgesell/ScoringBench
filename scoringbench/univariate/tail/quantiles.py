"""Upper quantile forecasts and finite-level diagnostics on a complete test fold."""

import numpy as np

from .spacings import mean_index

ANCHORS = (0.80, 0.90, 0.95)
TARGETS = (0.99, 0.995, 0.999)


def pinball(y, q, tau):
    """Return one quantile loss per observation, including non-exceedances."""
    residual = np.asarray(y) - q
    return np.maximum(tau * residual, (tau - 1) * residual)


def extrapolate(anchors):
    """Use the mean row-wise shape in the upper-tail adaptation of Eq. (3.36)."""
    ordered = np.sort(anchors, axis=0)
    q80, q90, q95 = ordered
    # Tied spacings have no log ratio. Keep these rows in the forecast loss.
    eligible = (q80 < q90) & (q90 < q95)
    xi = mean_index(ordered[:, eligible]) if eligible.any() else np.nan
    predictions = {tau: extrapolated_quantile(q90, q95, 0.05, tau, xi) for tau in TARGETS}
    return xi, predictions


def extrapolated_quantile(lower, base, p, tau, xi):
    """Extrapolate from quantiles at 1-2p and 1-p to tau > 1-p using Eq. (3.36)."""
    if not np.isfinite(xi):
        return np.full_like(base, np.nan, dtype=float)
    log_ratio = np.log(p / (1 - tau))
    if xi == 0:
        factor = log_ratio / np.log(2)
    else:
        factor = np.expm1(xi * log_ratio) / -np.expm1(-xi * np.log(2))
    return base + factor * (base - lower)


def quantile_scores(y, quantiles):
    """Report mean pinball loss and marginal calibration on all test rows."""
    y = np.asarray(y)
    out = {}
    for tau, q in quantiles.items():
        suffix = f"right_q{tau:g}"
        valid = np.isfinite(q).all()
        lo = float(np.mean(y > q)) if valid else np.nan
        hi = float(np.mean(y >= q)) if valid else np.nan
        out[f"pinball_{suffix}"] = float(pinball(y, q, tau).mean()) if valid else np.nan
        out[f"exceed_strict_{suffix}"] = lo
        out[f"exceed_inclusive_{suffix}"] = hi
        out[f"exceed_error_{suffix}"] = max(lo - (1 - tau), (1 - tau) - hi, 0.0)
    return out


def compare_quantiles(y, quantiles):
    """Use the same fitted forecast for the direct model and its EVT variant."""
    anchors = np.stack([quantiles[t] for t in ANCHORS])
    xi, evt = extrapolate(anchors)
    out = quantile_scores(y, {tau: quantiles[tau] for tau in (0.95, *TARGETS)})
    for tau, q in evt.items():
        out[f"evt_pinball_right_q{tau:g}"] = float(pinball(y, q, tau).mean())
    out["evt_xi"] = xi
    out["evt_flat_share"] = float(np.mean(anchors[2] == anchors[1]))
    return out
