"""Estimate fixed-level conditional spacings from held-out quantile forecasts."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from . import config
from .spacings import LEVELS, mean_index

TAIL_PROBS = (0.01, 0.005, 0.0025)


def split_rows(n):
    """Use separate rows for training, early stopping and the spacing statistic."""
    order = np.random.default_rng(0).permutation(n)
    return np.split(order, [8 * n // 10, 9 * n // 10])


def prepare(X, target):
    y = target.to_numpy(dtype=float)
    parts = split_rows(len(y))
    X = X.apply(lambda s: s.cat.codes if isinstance(s.dtype, pd.CategoricalDtype) else s)
    return X.to_numpy(dtype=float), y, parts


def quantiles(X, y, train, valid, test, grid):
    x_train, x_val, x_test = X[train], X[valid], X[test]
    for level in grid:
        model = HistGradientBoostingRegressor(
            loss="quantile", quantile=level, random_state=0, early_stopping=True
        )
        model.fit(x_train, y[train], X_val=x_val, y_val=y[valid])
        yield model.predict(x_test)


def severity_levels(p, tail_probs):
    tail = np.asarray(tail_probs)[:, None]
    return np.divide(p - tail, p, out=np.zeros((len(tail), len(p))), where=p > tail)


def positive_quantiles(X, y, train, valid, test, levels):
    tail = np.unique(
        np.round(
            np.r_[0.0025 * 2 ** (np.arange(31) / 4), np.arange(0.5, 1, 0.05), 0.99, 0.999, 0.9999], 10
        )
    )
    # Each row needs its own probability level after accounting for the zero atom.
    grid = np.unique(np.r_[1 - tail, levels.min(), levels.max()])
    upper = np.searchsorted(grid, levels).clip(1, len(grid) - 1)
    lower = upper - 1
    log_y = np.zeros_like(y)
    log_y[train] = np.log(y[train])
    log_y[valid] = np.log(y[valid])
    needed = np.unique(np.r_[lower, upper])
    predictions = np.empty((len(grid), len(test)))
    for i, pred in zip(needed, quantiles(X, log_y, train, valid, test, grid[needed])):
        predictions[i] = pred
    weight = (levels - grid[lower]) / (grid[upper] - grid[lower])
    cols = np.arange(len(test))
    return np.exp((1 - weight) * predictions[lower, cols] + weight * predictions[upper, cols])


def hurdle_estimate(X, y, train, valid, test, seed):
    if not np.any(y[train] > 0) or not np.any(y[valid] > 0):
        return np.nan, 0, int((y[train] > 0).sum()), 0, 0
    clf = HistGradientBoostingClassifier(random_state=seed, early_stopping=True)
    clf.fit(X[train], y[train] > 0, X_val=X[valid], y_val=y[valid] > 0)
    p = clf.predict_proba(X[test])[:, 1]
    levels = severity_levels(p, TAIL_PROBS)
    eligible = levels[1] > 0
    check = eligible & (levels[0] == 0)
    if check.any() and np.any(y[train] < 0):
        nonpos = train[y[train] <= 0]
        negative = HistGradientBoostingClassifier(random_state=seed, early_stopping=False)
        negative.fit(X[nonpos], y[nonpos] < 0)
        p_negative = (1 - p[check]) * negative.predict_proba(X[test[check]])[:, 1]
        eligible[check] = p_negative < LEVELS[0]
    levels = levels[:, eligible]
    atom = levels == 0
    levels[atom] = 0.5  # Placeholder restored to zero after interpolation.
    positive_train, positive_valid = [ix[y[ix] > 0] for ix in (train, valid)]
    if not eligible.any():
        return np.nan, 0, len(positive_train), 0, 0
    q = positive_quantiles(X, y, positive_train, positive_valid, test[eligible], levels)
    q[atom] = 0
    ties = np.any(np.diff(np.sort(q, axis=0), axis=0) == 0, axis=0).sum()
    return mean_index(q) if not ties else np.nan, eligible.sum(), len(positive_train), ties, atom.sum()


def direct_estimate(X, y, train, valid, test):
    q = np.stack(list(quantiles(X, y, train, valid, test, LEVELS)))
    crossed = np.any(np.diff(q, axis=0) < 0, axis=0).sum()
    if np.any(np.diff(np.sort(q, axis=0), axis=0) == 0):
        return np.nan, crossed
    return mean_index(q), crossed


def resample(parts, index, draw):
    if draw == 0:
        return parts
    rng = np.random.default_rng([2026, index, draw])
    return tuple(rng.choice(part, len(part)) for part in parts)


def uses_hurdle(y):
    """Choose the hurdle specification once from the original training rows."""
    return bool(np.mean(np.asarray(y) == 0) >= config.HURDLE_MIN_SHARE)


def refits(X, target, *, index, draws):
    """Yield the point fit (draw 0) and reproducible pairs bootstrap fits."""
    X, y, parts = prepare(X, target)
    hurdle = uses_hurdle(y[parts[0]])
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
    train, _, test = split_rows(len(target))
    hurdle = uses_hurdle(np.asarray(target)[train])
    if hurdle != ("eligible" in sample):
        raise ValueError("Refits do not match the dataset's hurdle selection")
    point = sample.xi.iloc[0]
    draws = sample.xi.iloc[1:].to_numpy()
    missing = np.isnan(draws)
    lower = np.sort(np.where(missing, -np.inf, draws))[9]
    upper = np.sort(np.where(missing, np.inf, draws))[-10]
    passes = np.isfinite(point) and lower > 0.05
    return {
        "n": len(target),
        "zero_share": float(np.mean(np.asarray(target) == 0)),
        "test_rows": int(sample.eligible.iloc[0]) if hurdle else len(test),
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
