"""Estimate the conditional tail index ξ at fixed quantile levels using Equation (2)."""

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from . import config
from .spacings import LEVELS, mean_index, pickands as pickands

TAIL_PROBS = (0.01, 0.005, 0.0025)
N_VALIDATION = 10_000


def fit_quantiles(x, y, validation):
    """Fit linear quantiles and predict on independent validation covariates."""
    design = np.column_stack((np.ones(len(y)), x))
    if len(y) * TAIL_PROBS[-1] < 30 * design.shape[1]:
        raise ValueError("Insufficient order per coefficient")
    weights = np.ones(len(y))
    initial = y >= np.quantile(y, 0.98)
    initial[::40] = True
    beta = np.array([weighted_fit(design, y, weights, p, initial) for p in TAIL_PROBS])
    return predict(beta, validation), predict(beta, design[:, 1:])


def predict(beta, x):
    return beta[:, :1] + np.einsum("ij,kj->ik", beta[:, 1:], x)


def prepare(X: pd.DataFrame, target: pd.Series):
    """Separate boosting, linear fitting and validation before resampling."""
    y = target.to_numpy(dtype=float)
    order = np.random.default_rng(0).permutation(len(y))
    fit, validation, train = np.split(order, [config.N_TEST, config.N_TEST + N_VALIDATION])
    if len(train) < config.CONTEXT_SIZE:
        raise ValueError("insufficient rows")
    X = X.apply(lambda s: s.cat.codes if isinstance(s.dtype, pd.CategoricalDtype) else s)
    return X, y, (train, fit, validation)


def held_out_design(X, target):
    X, y, parts = prepare(X, target)
    return direct_design(X, y, *parts)


def direct_design(X, y, train, fit, validation):
    # Learn a low-dimensional design independently of the regression sample.
    predictors = []
    for q in (0.95, 0.99):
        model = HistGradientBoostingRegressor(loss="quantile", quantile=q, random_state=0)
        model.fit(X.iloc[train], y[train])
        predictors.append(model.predict(X.iloc[np.r_[fit, validation]]))
    x, valid = np.split(np.column_stack(predictors), [len(fit)])
    if np.linalg.matrix_rank(x - x.mean(axis=0)) < 2:
        return None
    center, scale = x.mean(axis=0), x.std(axis=0)
    return (x - center) / scale, y[fit], (valid - center) / scale


def weighted_fit(design, y, weights, p, initial):
    """Solve the weighted dual, adding omitted rows until all dual signs agree."""
    active = initial & (weights > 0)
    scale = max(1.0, np.max(np.abs(y)) / 1000)
    rhs = p * np.einsum("ij,i->j", design, weights)
    while True:
        fit = linprog(
            -y[active] / scale,
            A_eq=design[active].T,
            b_eq=rhs,
            bounds=np.column_stack((np.zeros(active.sum()), weights[active])),
            method="highs-ds",
        )
        if fit.status == 2 and np.any(~active & (weights > 0)):
            active = weights > 0
            continue
        if not fit.success:
            raise RuntimeError(fit.message)
        q = np.einsum("ij,j->i", design, -fit.eqlin.marginals * scale)
        # Excluded variables are fixed at zero. A positive residual violates optimality.
        missing = ~active & (weights > 0) & (y > q + 1e-8 * scale)
        if not missing.any():
            return -fit.eqlin.marginals * scale
        active |= missing


def fit_log_severity(x, y, v, levels):
    """Fit the positive log response on a grid and interpolate at each requested level."""
    tail = np.unique(
        np.round(
            np.r_[0.0025 * 2 ** (np.arange(31) / 4), np.arange(0.5, 1, 0.05), 0.99, 0.999, 0.9999], 10
        )
    )
    grid = np.unique(np.r_[(1 - tail)[::-1], levels.min(), levels.max()])
    upper = np.searchsorted(grid, levels).clip(1, len(grid) - 1)
    lower = upper - 1
    design = np.column_stack((np.ones(len(y)), x))
    log_y = np.log(y)
    predictions = np.empty((len(grid), len(v)))
    for i in np.unique(np.r_[lower, upper]):
        p = 1 - grid[i]
        fit = linprog(
            -log_y, A_eq=design.T, b_eq=p * design.sum(axis=0), bounds=(0, 1), method="highs-ipm"
        )
        if not fit.success:
            raise RuntimeError(fit.message)
        predictions[i] = predict(-fit.eqlin.marginals[None, :], v)[0]
    weight = (levels - grid[lower]) / (grid[upper] - grid[lower])
    cols = np.arange(len(v))
    return np.exp((1 - weight) * predictions[lower, cols] + weight * predictions[upper, cols])


def severity_levels(p, tail_probs):
    """Invert the atom plus positive distribution, encoding the atom by level zero."""
    tail = np.asarray(tail_probs)[:, None]
    return np.divide(p - tail, p, out=np.zeros((len(tail), len(p))), where=p > tail)


def hurdle_estimate(X, y, train, fit, val, seed):
    if not np.any(y[train] > 0) or not np.any(y[fit] > 0):
        return np.nan, 0, int((y[fit] > 0).sum()), 0, 0
    probability = HistGradientBoostingClassifier(random_state=seed).fit(X.iloc[train], y[train] > 0)
    p = probability.predict_proba(X.iloc[val])[:, 1]
    levels = severity_levels(p, TAIL_PROBS)
    eligible = levels[1] > 0
    # On a signed response, a nonpositive first quantile need not be at the atom.
    check = eligible & (levels[0] == 0)
    if check.any() and np.any(y[train] < 0):
        nonpos = train[y[train] <= 0]
        negative = HistGradientBoostingClassifier(random_state=seed, early_stopping=False)
        negative.fit(X.iloc[nonpos], y[nonpos] < 0)
        p_negative = (1 - p[check]) * negative.predict_proba(X.iloc[val[check]])[:, 1]
        eligible[check] = p_negative < LEVELS[0]
    levels = levels[:, eligible]
    atom = levels == 0
    # Use a valid placeholder for the atom and restore exact zeros before sorting.
    levels[atom] = 0.5
    a, b = [ix[y[ix] > 0] for ix in (train, fit)]
    if not eligible.any():
        return np.nan, 0, len(b), 0, 0
    features = []
    for level in (0.95, 0.99):
        m = HistGradientBoostingRegressor(random_state=seed, loss="quantile", quantile=level)
        m.fit(X.iloc[a], np.log(y[a]))
        features.append(m.predict(X.iloc[np.r_[b, val[eligible]]]))
    x, v = np.split(np.column_stack(features), [len(b)])
    center, scale = x.mean(axis=0), x.std(axis=0)
    if np.linalg.matrix_rank(x - center) < 2:
        return np.nan, eligible.sum(), len(b), 0, atom.sum()
    q = fit_log_severity((x - center) / scale, y[b], (v - center) / scale, levels)
    q[atom] = 0
    ties = np.any(np.diff(np.sort(q, axis=0), axis=0) == 0, axis=0).sum()
    return mean_index(q) if not ties else np.nan, eligible.sum(), len(b), ties, atom.sum()


def resample(parts, index, draw):
    if draw == 0:
        return parts
    rng = np.random.default_rng([2026, index, draw])
    return tuple(rng.choice(part, len(part)) for part in parts)


def direct_estimate(X, y, train, fit, val):
    design = direct_design(X, y, train, fit, val)
    if design is None:
        return np.nan, -1
    q, _ = fit_quantiles(*design)
    crossed = np.any(np.diff(q, axis=0) < 0, axis=0).sum()
    if np.any(np.diff(np.sort(q, axis=0), axis=0) == 0):
        return np.nan, crossed
    return mean_index(q), crossed


def uses_hurdle(y):
    """Select the upper-tail model once from the original dataset."""
    return bool(np.mean(np.asarray(y) == 0) >= config.HURDLE_MIN_SHARE)


def refits(X, target, *, index, draws):
    """Yield the point fit (draw 0) and reproducible pairs bootstrap fits."""
    X, y, parts = prepare(X, target)
    hurdle = uses_hurdle(y)
    for draw in draws:
        rows = resample(parts, index, draw)
        if hurdle:
            value, eligible, count, ties, zeros = hurdle_estimate(X, y, *rows, 0)
            yield dict(
                draw=draw, xi=value, eligible=eligible, positive_fit=count, ties=ties, zero_first=zeros
            )
        else:
            value, crossed = direct_estimate(X, y, *rows)
            yield dict(draw=draw, xi=value, crossed=crossed)


def summarize(sample, target):
    """Bound each percentile by placing undefined draws at the adverse extreme."""
    sample = sample.sort_values("draw")
    if sample.draw.tolist() != list(range(200)):
        raise ValueError("Expected draw 0 and exactly one copy of each draw 1 through 199")
    hurdle = uses_hurdle(target)
    if hurdle != ("eligible" in sample):
        raise ValueError("Refits do not match the dataset's hurdle selection")
    point = sample.xi.iloc[0]
    draws = sample.xi.iloc[1:].to_numpy()
    missing = np.isnan(draws)
    lower = np.sort(np.where(missing, -np.inf, draws))[9]
    upper = np.sort(np.where(missing, np.inf, draws))[-10]
    passes = np.isfinite(point) and lower > 0
    return {
        "n": len(target),
        "zero_share": float(np.mean(np.asarray(target) == 0)),
        "validation_rows": int(sample.eligible.iloc[0]) if hurdle else N_VALIDATION,
        "zero_first": int(sample.zero_first.iloc[0]) if hurdle else np.nan,
        "xi": float(point),
        "hurdle": hurdle,
        "lower": float(lower) if np.isfinite(lower) else np.nan,
        "upper": float(upper) if np.isfinite(upper) else np.nan,
        "undefined": int(missing.sum()),
        "status": "HEAVY" if passes else "inconclusive",
    }


def screen(X, target, *, index):
    """Screen a candidate with the same estimator and interval as Table 1."""
    return summarize(pd.DataFrame(refits(X, target, index=index, draws=range(200))), target)
