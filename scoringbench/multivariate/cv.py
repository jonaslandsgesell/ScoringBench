"""Cross-validation loop for the multivariate benchmark.

Public API
----------
run_fold(X_train, X_test, Y_train, Y_test, model_factories, seed) -> dict
    Fit and evaluate every model on one pre-split fold.
    Returns {model_name: {metric: value, ...}, ...}
"""

import gc
import json
import time
import traceback
from typing import Callable

import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer

from .metrics import compute_metrics
from .wrappers import MultivariateWrapper


def _impute_inplace(X_train: pd.DataFrame, X_test: pd.DataFrame) -> None:
    """Impute missing feature values (fit on train, apply to both)."""
    if X_train.isna().sum().sum() == 0 and X_test.isna().sum().sum() == 0:
        return
    numeric_cols = X_train.select_dtypes(include=[np.number]).columns
    categorical_cols = X_train.select_dtypes(exclude=[np.number]).columns

    if len(numeric_cols) > 0:
        imp = SimpleImputer(strategy="median")
        imp.fit(X_train[numeric_cols])
        X_train[numeric_cols] = imp.transform(X_train[numeric_cols])
        X_test[numeric_cols] = imp.transform(X_test[numeric_cols])

    if len(categorical_cols) > 0:
        imp = SimpleImputer(strategy="most_frequent")
        imp.fit(X_train[categorical_cols])
        X_train[categorical_cols] = imp.transform(X_train[categorical_cols])
        X_test[categorical_cols] = imp.transform(X_test[categorical_cols])


def _standardize_targets(Y_train: pd.DataFrame, Y_test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Standardize each target with the mean and standard deviation of the training fold.

    Without this, the Energy and Variogram Scores are dominated by the target with
    the largest scale and lose the dependence between targets. The map is fixed
    per fold and does not use the test targets, so the scores stay proper.
    """
    mean = Y_train.mean(axis=0)
    std = Y_train.std(axis=0, ddof=0)
    if (std == 0).any():
        raise ValueError(f"Targets constant in the training fold: {list(std.index[std == 0])}")
    return (Y_train - mean) / std, (Y_test - mean) / std


def run_fold(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    Y_train: pd.DataFrame,
    Y_test: pd.DataFrame,
    model_factories: dict[str, Callable],
    seed: int,
) -> dict:
    """Fit and evaluate every model on one fold.

    Each factory returns a fresh :class:`MultivariateWrapper`. Models emit a
    ``MultivariateSamplePrediction`` via ``predict_ensemble``; scoring is done
    on those draws directly. Models without predictive samples are reported as
    failures, like other fit or prediction errors. All models are fit and scored
    on targets standardized with the training fold's mean and standard deviation.
    """
    _impute_inplace(X_train, X_test)
    Y_train, Y_test = _standardize_targets(Y_train, Y_test)

    y_test_np = np.asarray(Y_test, dtype=np.float64)
    if y_test_np.ndim == 1:
        y_test_np = y_test_np[:, None]

    fold_results: dict[str, dict] = {}

    for name, factory in model_factories.items():
        print(f"    [{name}] fitting …", flush=True)
        try:
            model: MultivariateWrapper = factory()

            # Timing is split by PHASE and reported as both parts plus a total.
            # ``train_time`` is the END-TO-END cost and ``fit_time`` /
            # ``predict_time`` keep the split visible.
            #
            # perf_counter is monotonic: it measures elapsed wall time and is
            # immune to system-clock adjustments.
            t0 = time.perf_counter()
            model.fit(X_train, Y_train)
            fit_time = time.perf_counter() - t0

            t1 = time.perf_counter()
            pred = model.predict_ensemble(X_test)
            predict_time = time.perf_counter() - t1
            metrics = compute_metrics(pred, y_test_np)

            # The conditional CRPS and conditional scaled CRPS need the fitted
            # sequential conditionals scored on the observed targets, not just
            # the emitted sample ensemble, so only wrappers that expose them
            # (chained and independent) report them.
            for key in ("conditional_crps", "conditional_scrps"):
                if hasattr(model, key):
                    try:
                        metrics[key] = float(getattr(model, key)(X_test, y_test_np))
                    except Exception as exc:  # never let a conditional score sink a fold
                        print(f"    [{name}] {key} skipped: "
                              f"{type(exc).__name__}: {exc}")

            metrics["fit_time"] = fit_time
            metrics["predict_time"] = predict_time
            metrics["train_time"] = fit_time + predict_time

            del model
            gc.collect()
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

            metrics_display = {
                k: (float(v) if v is not None else None) for k, v in metrics.items()
            }
            print(f"    [{name}] {json.dumps(metrics_display, indent=2)}")
            fold_results[name] = metrics

        except Exception as e:
            print(f"    [{name}] FAILED with error: {type(e).__name__}: {str(e)}")
            traceback.print_exc()
            fold_results[name] = {
                "error": str(e),
                "error_type": type(e).__name__,
                "train_time": None,
                "fit_time": None,
                "predict_time": None,
            }
            try:
                gc.collect()
            except Exception:
                pass
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    return fold_results
