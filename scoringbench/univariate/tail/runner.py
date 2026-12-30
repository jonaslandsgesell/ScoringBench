"""Tail track loop: small training contexts, one large fixed test set, tail scores.

Per dataset, a seeded permutation fixes ``n_test`` test rows; the other rows are the pool.
Each resample takes ``context_size`` pool rows as training data (stored as ``fold`` = resample index),
fits every model through :func:`cv.run_fold` and scores all test rows with :mod:`.metrics`.
Thresholds come from the training rows only. Right tail: their q0.99 and u(x), a q0.95 gradient-boosting
fit; left tail: their q0.01 and a q0.05 fit.
"""

from __future__ import annotations

import dataclasses
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

from . import config as tcfg
from .quantiles import ANCHORS, TARGETS, compare_quantiles
from .spacings import LEVELS, mean_index
from .metrics import (brier_curve, calibration_errors, elementary_quantile_scores, exceedance_brier, excess_crps, fz0_shift,
                      conditional_pareto_logs, mean_scores, orient, tail_calibration,
                      tail_scores, var_es)
from ..cv import run_fold
from .data import load_tail_dataset
from ..discreteness import target_discreteness
from ..results import save_fold_parquet
from ..wrappers.base import DistributionPrediction


def reference_u(X_ctx: pd.DataFrame, y_ctx: np.ndarray, X_test: pd.DataFrame, q: float) -> np.ndarray:
    """u(x): a q-quantile gradient-boosting fit on the training rows, shared by all models.

    The q = 0.95 fit alone is exceeded by 12-14% of test rows, so it is shifted by the q-quantile of its
    5-fold out-of-fold residuals on the training rows (conformalized quantile regression).
    """
    def codes(X):
        return X.apply(lambda s: s.cat.codes.where(s.notna(), np.nan) if isinstance(s.dtype, pd.CategoricalDtype) else s)
    X_ctx, X_test = codes(X_ctx), codes(X_test)
    keep = [c for c in X_ctx.columns if X_ctx[c].nunique(dropna=True) > 1]
    X_ctx, X_test = X_ctx[keep], X_test[keep]

    def fit(X, y):
        return HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=200, learning_rate=0.05,
                                             random_state=0).fit(X, y)
    oof = np.empty(len(y_ctx))
    for tr, va in KFold(5, shuffle=True, random_state=0).split(X_ctx):
        oof[va] = fit(X_ctx.iloc[tr], y_ctx[tr]).predict(X_ctx.iloc[va])
    shift = np.quantile(y_ctx - oof, q)
    return fit(X_ctx, y_ctx).predict(X_test) + shift


def tail_calibration_columns(cal: dict) -> dict[str, float]:
    """tailcal_occurrence_<side>_<u> and tailcal_severity_<side>_<u> of one resample; NaN when fewer than
    MIN_EXCEEDANCES test rows lie beyond u."""
    out = {}
    for name, c in cal.items():
        occ, ks = calibration_errors(c["n_exc"], c["expected"], c["pit"])
        few = c["n_exc"] < tcfg.MIN_EXCEEDANCES
        out[f"tailcal_occurrence_{name}"] = float("nan") if few else occ
        out[f"tailcal_severity_{name}"] = float("nan") if few else ks
    return out


def order_statistics(y: np.ndarray) -> dict | None:
    """Keep positive order thresholds with at least one strict exceedance."""
    ys = np.sort(y)[::-1]
    ks = (int(f * len(y)) for f in tcfg.BO_K_FRACTIONS)
    t = {k: ys[k] for k in ks if 0 < k < len(ys) and 0 < ys[k] < ys[0]}
    if not t:
        return None
    return {"t": t, "n_above": {k: int((y > u).sum()) for k, u in t.items()},
            "logs": dict.fromkeys(t, 0.0), "crps": dict.fromkeys(t, 0.0),
            "brier": dict.fromkeys(t, 0.0)}


def accumulate_order_statistics(os_: dict, edges, probas, y: np.ndarray) -> None:
    """Accumulate row-wise scores at the same thresholds across all chunks."""
    for k, t in os_["t"].items():
        above = y > t
        if above.any():
            e = edges[above] if np.ndim(edges) == 2 else edges
            p, observed = probas[above], y[above]
            os_["logs"][k] += float(conditional_pareto_logs(e, p, observed, t).sum())
            os_["crps"][k] += float(excess_crps(e, p, observed, t).sum())
        os_["brier"][k] += float(exceedance_brier(edges, probas, y, t).sum())


def order_statistic_columns(os_: dict | None) -> dict[str, float]:
    """pareto_logs_right, owcrps_right and owcrps_brier_right, each the mean over the k of BO_K_FRACTIONS.

    The Pareto, CRPS and Brier sums are divided by the number of exceedances, a constant shared by all models, so that
    every k weighs alike.
    """
    if os_ is None:
        return {"pareto_logs_right": float("nan"), "owcrps_right": float("nan"), "owcrps_brier_right": float("nan")}
    logs = [os_["logs"][k] / os_["n_above"][k] for k in os_["t"]]
    crps = [os_["crps"][k] / os_["n_above"][k] for k in os_["t"]]
    both = [(os_["crps"][k] + os_["brier"][k]) / os_["n_above"][k] for k in os_["t"]]
    return {"pareto_logs_right": float(np.mean(logs)), "owcrps_right": float(np.mean(crps)),
            "owcrps_brier_right": float(np.mean(both))}


def murphy_grid(y: np.ndarray) -> np.ndarray:
    """The thresholds theta of the Murphy diagrams: upper test-set quantiles, the same for every model and resample."""
    return np.quantile(y, 1 - np.geomspace(0.05, 1 / len(y), tcfg.MURPHY_GRID))


def accumulate_murphy(mur: dict, edges, probas, y: np.ndarray, quantiles: dict) -> None:
    """Add one chunk of test rows to the sums of the elementary quantile scores and the Brier scores."""
    for tau in tcfg.MURPHY_LEVELS:
        mur[f"q{tau:g}"] += elementary_quantile_scores(quantiles[tau], y, mur["theta"], tau).sum(axis=0)
    mur["brier"] += brier_curve(edges, probas, y, mur["theta"]).sum(axis=0)


def murphy_columns(mur: dict, n: int) -> dict[str, float]:
    """murphy_theta_<j>, murphy_q<level>_<j> and murphy_brier_<j>: the grid and the mean scores at each theta_j."""
    out = {}
    for key, v in mur.items():
        out.update({f"murphy_{key}_{j}": float(x if key == "theta" else x / n) for j, x in enumerate(v)})
    return out


def resample_thresholds(X_ctx: pd.DataFrame, y_ctx: np.ndarray, X_test: pd.DataFrame) -> dict[str, np.ndarray]:
    n = len(X_test)
    return {"right_q99": np.full(n, np.quantile(y_ctx, 0.99)), "right_cond": reference_u(X_ctx, y_ctx, X_test, 0.95),
            "left_q01": np.full(n, np.quantile(y_ctx, 0.01)), "left_cond": reference_u(X_ctx, y_ctx, X_test, 0.05)}


def beyond(y: np.ndarray, u: np.ndarray, name: str) -> np.ndarray:
    """Rows in the tail that threshold ``name`` = "<side>_<u>" cuts off."""
    return y > u if name.startswith("right") else y < u


def smooth_sigmas(y_ctx: np.ndarray) -> dict[str, float]:
    """Scale of each smooth weight, a tail width in units of y: q0.99 - q0.95 on the right, q0.05 - q0.01 on
    the left. 0 when the quantiles tie, for example on an atom; the smooth score is then NaN."""
    q01, q05, q95, q99 = np.quantile(y_ctx, [0.01, 0.05, 0.95, 0.99])
    return {"right_q99": float(q99 - q95), "left_q01": float(q05 - q01)}


def atom_intervals(y_ctx: np.ndarray) -> list[tuple[float, float]]:
    """[a - d, a + d] for every training value a that at least ATOM_MIN_SHARE of the training targets equal;
    d is half the gap from a to the nearest other training value."""
    vals, counts = np.unique(y_ctx, return_counts=True)
    out = []
    for i in np.flatnonzero(counts >= tcfg.ATOM_MIN_SHARE * len(y_ctx)):
        gaps = np.diff(vals)[max(i - 1, 0):i + 1]
        if len(gaps):
            d = 0.5 * gaps.min()
            out.append((float(vals[i] - d), float(vals[i] + d)))
    return out


def _done_resamples(output_dir: Path, model: str, ds_name: str) -> set[int]:
    """Resamples with a stored non-error row; error rows are run again."""
    f = output_dir / "raw" / model / f"{ds_name}.parquet"
    if not f.exists():
        return set()
    df = pd.read_parquet(f)
    if "error" in df.columns:
        df = df[df["error"].isna()]
    if not df.empty and "pinball_right_q0.99" not in df:
        raise ValueError(f"{f} predates quantile scoring. Choose a fresh --output_dir.")
    return set(df["fold"].astype(int))


def _rows(dist: DistributionPrediction, rows: slice) -> DistributionPrediction:
    """The prediction for test rows ``rows``; a 1-D grid shared by all rows is kept whole."""
    def cut(a):
        return None if a is None else (a[rows] if np.ndim(a) == 2 else a)
    out = dataclasses.replace(
        dist, probas=dist.probas[rows], bin_edges=cut(dist.bin_edges),
        bin_midpoints=cut(dist.bin_midpoints), mean=np.asarray(dist.mean)[rows],
        cdf_nodes=None if dist.cdf_nodes is None else tuple(cut(a) for a in dist.cdf_nodes))
    out._median = None if dist._median is None else dist._median[rows]
    return out


def _evaluator(thresholds: dict[str, np.ndarray], shifts: dict[str, float], sigmas: dict[str, float],
               atoms: list[tuple[float, float]], mu_floor: float, n_exc: dict[str, int], chunk: int) -> Callable:
    """Tail scores of both sides; mean scores; tail calibration errors at the CALIBRATION_THRESHOLDS."""
    def evaluate(model, X_test, y_test):
        t0 = time.perf_counter()
        dist = model.predict_distribution(X_test)
        predict_time = time.perf_counter() - t0
        parts = []
        cal = {k: {"n_exc": n_exc[k], "expected": 0.0, "pit": []}
               for k in tcfg.CALIBRATION_THRESHOLDS}
        os_ = order_statistics(np.asarray(y_test, dtype=float))
        levels = sorted(set(ANCHORS + TARGETS + LEVELS + tcfg.MURPHY_LEVELS))
        quantiles = {tau: np.empty(len(y_test)) for tau in levels}
        theta = murphy_grid(np.asarray(y_test, dtype=float))
        mur = {"theta": theta, "brier": np.zeros(len(theta))} | {f"q{t:g}": np.zeros(len(theta)) for t in tcfg.MURPHY_LEVELS}
        for s in range(0, len(y_test), chunk):
            rows = slice(s, s + chunk)
            d = _rows(dist, rows)
            parts.append(tail_scores(d, y_test[rows], {k: thresholds[k][rows] for k in tcfg.SCORED_THRESHOLDS},
                                     shifts, sigmas, atoms))
            nat = d.native
            for tau in levels:
                quantiles[tau][rows] = var_es(nat.bin_edges, nat.probas, tau)[0]
            for k in tcfg.CALIBRATION_THRESHOLDS:
                e, p, yy, uu = orient(nat.bin_edges, nat.probas, y_test[rows], thresholds[k][rows], k.split("_")[0])
                sf, pit = tail_calibration(e, p, yy, uu)
                cal[k]["expected"] += float(sf.sum())
                cal[k]["pit"] += pit[~np.isnan(pit)].tolist()
            accumulate_murphy(mur, nat.bin_edges, nat.probas, np.asarray(y_test[rows], dtype=float),
                              {tau: quantiles[tau][rows] for tau in tcfg.MURPHY_LEVELS})
            if os_ is not None:
                accumulate_order_statistics(os_, nat.bin_edges, nat.probas, np.asarray(y_test[rows], dtype=float))
        metrics = {k: float(np.mean(np.concatenate([p[k] for p in parts]))) for k in parts[0]}
        for name in tcfg.SCORED_THRESHOLDS:
            if n_exc[name] < tcfg.MIN_EXCEEDANCES:   # too few test rows beyond u to tell models apart
                for k in metrics:
                    if k.startswith((f"twcrps_{name}", f"twcrts_{name}")):
                        metrics[k] = float("nan")
        for side, name in tcfg.FZ0_THRESHOLDS.items():
            if n_exc[name] < tcfg.MIN_EXCEEDANCES:
                metrics[f"fz0_{side}"] = float("nan")
        metrics.update(mean_scores(y_test, np.asarray(dist.mean, dtype=float), mu_floor))
        metrics.update(tail_calibration_columns(cal))
        metrics.update(order_statistic_columns(os_))
        metrics.update(compare_quantiles(y_test, quantiles))
        try:
            metrics["conditional_xi_right"] = mean_index(np.stack([quantiles[tau] for tau in LEVELS]))
        except ValueError:
            metrics["conditional_xi_right"] = float("nan")
        metrics.update(murphy_columns(mur, len(y_test)))
        return metrics, predict_time
    return evaluate


def run_tail_benchmark(
    datasets: list[dict],
    model_factories: dict[str, Callable],
    output_dir: Path,
    *,
    context_size: int,
    n_resamples: int,
    n_test: int,
    seed: int,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sep = "=" * 70
    print(sep)
    print(f"ScoringBench tail track  |  {len(datasets)} datasets  |  {len(model_factories)} models  |  "
          f"{context_size} training rows x {n_resamples} resamples, {n_test} test rows")
    print(sep)
    for ds in datasets:
        name = ds["name"]
        print(f"\n{sep}\nDataset: {name}\n{sep}")
        X, y = load_tail_dataset(ds)
        y_np = y.to_numpy(dtype=float)
        if len(y) < n_test + context_size:
            raise ValueError(f"{name}: {len(y)} rows, need n_test + context_size = {n_test + context_size}")
        score_density = not target_discreteness(y_np, name=name)["is_discrete"]
        perm = np.random.default_rng(seed).permutation(len(y))
        test, pool = perm[:n_test], perm[n_test:]
        X_te, y_te = X.iloc[test].reset_index(drop=True), y_np[test]
        for r in range(n_resamples):
            todo = {m: f for m, f in model_factories.items() if r not in _done_resamples(output_dir, m, name)}
            if not todo:
                print(f"  resample {r}: all models present, skipping")
                continue
            ctx = np.random.default_rng([seed, context_size, r]).choice(pool, context_size, replace=False)
            X_ctx, y_ctx = X.iloc[ctx].reset_index(drop=True), y_np[ctx]
            thresholds = resample_thresholds(X_ctx, y_ctx, X_te)
            n_exc = {k: int(beyond(y_te, u, k).sum()) for k, u in thresholds.items()}
            atoms = atom_intervals(y_ctx)
            print(f"\n  resample {r + 1}/{n_resamples}  [{context_size} train / {n_test} test]  "
                  f"test rows beyond u: {n_exc}  atom intervals: {atoms}", flush=True)
            fold = run_fold(X_ctx, X_te, pd.Series(y_ctx), pd.Series(y_te), todo, seed,
                            score_density=score_density,
                            evaluate=_evaluator(thresholds, {"right": fz0_shift(y_ctx), "left": fz0_shift(-y_ctx)},
                                                smooth_sigmas(y_ctx), atoms, 1e-3 * float(np.mean(np.abs(y_ctx))),
                                                n_exc, tcfg.SCORE_CHUNK))
            save_fold_parquet(fold, output_dir, name, r)
    print(f"\n{sep}\nTail track complete. Results in: {output_dir}\n{sep}")
