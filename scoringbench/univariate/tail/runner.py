"""Tail track loop: small training contexts, one large fixed test set, tail scores.

Per dataset, a seeded permutation fixes ``n_test`` test rows; the other rows are the pool.
Each draw takes ``context_size`` pool rows as training data (stored as ``fold`` = draw index),
fits every model through :func:`cv.run_fold` and scores all test rows with :mod:`.metrics`.
Thresholds come from the training rows only: their q0.99, their max, and u(x), the q0.95 of
a gradient-boosting model fitted to them. The max and u(x) lie beyond what most training rows
show, so the scores test what a model predicts past its data.
"""

from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

from . import config as tcfg
from .metrics import calibration_errors, fz0_shift, mean_scores, tail_calibration, tail_scores
from ..cv import run_fold
from ..datasets import load_dataset
from ..discreteness import target_discreteness
from ..results import save_fold_parquet
from ..wrappers.base import DistributionPrediction


def load_tail_dataset(ds: dict) -> tuple[pd.DataFrame, pd.Series]:
    X, y = load_dataset({k: v for k, v in ds.items() if k != "drop"})
    X = X.drop(columns=ds["drop"])
    ok = np.isfinite(y.to_numpy(dtype=float))
    return X[ok].reset_index(drop=True), y[ok].reset_index(drop=True)


def reference_u(X_ctx: pd.DataFrame, y_ctx: np.ndarray, X_test: pd.DataFrame) -> np.ndarray:
    """u(x): a q0.95 gradient-boosting fit on the training rows, shared by all models.

    The fit alone is exceeded by 12-14% of test rows, so it is shifted by the 0.95-quantile of its
    5-fold out-of-fold residuals on the training rows (conformalized quantile regression).
    """
    def codes(X):
        return X.apply(lambda s: s.cat.codes.where(s.notna(), np.nan) if isinstance(s.dtype, pd.CategoricalDtype) else s)
    X_ctx, X_test = codes(X_ctx), codes(X_test)
    keep = [c for c in X_ctx.columns if X_ctx[c].nunique(dropna=True) > 1]
    X_ctx, X_test = X_ctx[keep], X_test[keep]

    def fit(X, y):
        return HistGradientBoostingRegressor(loss="quantile", quantile=0.95, max_iter=200, learning_rate=0.05,
                                             random_state=0).fit(X, y)
    oof = np.empty(len(y_ctx))
    for tr, va in KFold(5, shuffle=True, random_state=0).split(X_ctx):
        oof[va] = fit(X_ctx.iloc[tr], y_ctx[tr]).predict(X_ctx.iloc[va])
    shift = np.quantile(y_ctx - oof, 0.95)
    return fit(X_ctx, y_ctx).predict(X_test) + shift


def tail_calibration_columns(cal: dict) -> dict[str, float]:
    """tailcal_occ_<u> and tailcal_ks_<u> of one draw; NaN when fewer than MIN_EXCEEDANCES test rows lie above u."""
    out = {}
    for name, c in cal.items():
        occ, ks = calibration_errors(c["n_exc"], c["expected"], c["pit"])
        few = c["n_exc"] < tcfg.MIN_EXCEEDANCES
        out[f"tailcal_occ_{name}"] = float("nan") if few else occ
        out[f"tailcal_ks_{name}"] = float("nan") if few else ks
    return out


def smooth_sigma(y_ctx: np.ndarray) -> float:
    """Scale of the smooth weight: q0.99 - q0.95 of the training targets, a tail width in units of y."""
    q95, q99 = np.quantile(y_ctx, [0.95, 0.99])
    if not q99 > q95:
        raise ValueError(f"q0.99 = q0.95 = {q99} in the training targets: no scale for the smooth weight")
    return float(q99 - q95)


def _done_draws(output_dir: Path, model: str, ds_name: str) -> set[int]:
    """Draws with a stored non-error row; error rows are run again."""
    f = output_dir / "raw" / model / f"{ds_name}.parquet"
    if not f.exists():
        return set()
    df = pd.read_parquet(f)
    if "error" in df.columns:
        df = df[df["error"].isna()]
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


def _evaluator(thresholds: dict[str, np.ndarray], c: float, sigma: float, mu_floor: float, n_exc: dict[str, int],
               chunk: int) -> Callable:
    """twCRPS at the SCORED_THRESHOLDS; mean scores; tail calibration errors at every threshold, raw record as JSON."""
    def evaluate(model, X_test, y_test):
        t0 = time.perf_counter()
        dist = model.predict_distribution(X_test)
        predict_time = time.perf_counter() - t0
        parts = []
        cal = {k: {"n_exc": n_exc[k], "expected": 0.0, "pit": []} for k in thresholds}
        for s in range(0, len(y_test), chunk):
            rows = slice(s, s + chunk)
            d = _rows(dist, rows)
            parts.append(tail_scores(d, y_test[rows], {k: thresholds[k][rows] for k in tcfg.SCORED_THRESHOLDS},
                                     c, sigma))
            nat = d.native
            for k, u in thresholds.items():
                sf, pit = tail_calibration(nat.bin_edges, nat.probas, y_test[rows], u[rows])
                cal[k]["expected"] += float(sf.sum())
                cal[k]["pit"] += np.round(pit[~np.isnan(pit)], 5).tolist()
        metrics = {k: float(np.mean(np.concatenate([p[k] for p in parts]))) for k in parts[0]}
        for name in tcfg.SCORED_THRESHOLDS:
            if n_exc[name] < tcfg.MIN_EXCEEDANCES:   # too few test rows above u to tell models apart
                for k in metrics:
                    if k.startswith(f"twcrps_{name}"):
                        metrics[k] = float("nan")
        metrics.update(mean_scores(y_test, np.asarray(dist.mean, dtype=float), mu_floor))
        metrics.update(tail_calibration_columns(cal))
        metrics["tail_calibration"] = json.dumps(cal)
        return metrics, predict_time
    return evaluate


def run_tail_benchmark(
    datasets: list[dict],
    model_factories: dict[str, Callable],
    output_dir: Path,
    *,
    context_size: int,
    n_draws: int,
    n_test: int,
    seed: int,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sep = "=" * 70
    print(sep)
    print(f"ScoringBench tail track  |  {len(datasets)} datasets  |  {len(model_factories)} models  |  "
          f"{context_size} training rows x {n_draws} draws, {n_test} test rows")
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
        for r in range(n_draws):
            todo = {m: f for m, f in model_factories.items() if r not in _done_draws(output_dir, m, name)}
            if not todo:
                print(f"  draw {r}: all models present, skipping")
                continue
            ctx = np.random.default_rng([seed, context_size, r]).choice(pool, context_size, replace=False)
            X_ctx, y_ctx = X.iloc[ctx].reset_index(drop=True), y_np[ctx]
            thresholds = {"q99": np.full(n_test, np.quantile(y_ctx, 0.99)),
                          "max": np.full(n_test, y_ctx.max()),
                          "cond": reference_u(X_ctx, y_ctx, X_te)}
            n_exc = {k: int((y_te > u).sum()) for k, u in thresholds.items()}
            print(f"\n  draw {r + 1}/{n_draws}  [{context_size} train / {n_test} test]  "
                  f"test rows above u: {n_exc}", flush=True)
            fold = run_fold(X_ctx, X_te, pd.Series(y_ctx), pd.Series(y_te), todo, seed,
                            score_density=score_density,
                            evaluate=_evaluator(thresholds, fz0_shift(y_ctx), smooth_sigma(y_ctx),
                                                1e-3 * float(np.mean(np.abs(y_ctx))), n_exc,
                                                tcfg.SCORE_CHUNK))
            save_fold_parquet(fold, output_dir, name, r)
    print(f"\n{sep}\nTail track complete. Results in: {output_dir}\n{sep}")
