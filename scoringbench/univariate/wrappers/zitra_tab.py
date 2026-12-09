"""Zitra-Tab-3.5 probabilistic regression wrapper for ScoringBench.

Wraps the public Zitra-Tab-3.5 engine (`tomcupr/Zitra-Tab-3.5`, Apache-2.0 code
with commercially permissive zero-revenue-cap weights: Apache-2.0, OpenMDW-1.1,
BSD-3-Clause, and MIT) into ScoringBench's shared ``quantiles_to_distribution``
interface.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from .base import DistributionPrediction, ProbabilisticWrapper
from .quantile_based import quantiles_to_distribution


def _coerce_datetime_columns(X):
    """Convert any datetime columns in a DataFrame to float64 Unix seconds."""
    if not isinstance(X, pd.DataFrame):
        return X
    dt_cols = [
        c for c in X.columns if pd.api.types.is_datetime64_any_dtype(X[c].dtype)
    ]
    if not dt_cols:
        return X
    X = X.copy()
    for c in dt_cols:
        ns = X[c].astype("int64")
        X[c] = np.where(X[c].isna(), np.nan, ns.astype(np.float64) / 1e9)
    return X


def _is_zitra_date_string(s: pd.Series) -> bool:
    """Mirror Zitra's string-date detection (``zitra_tab_preprocess._fit_schema_and_encoders``)."""
    s_str = s.dropna().astype(str).str.strip()
    if len(s_str) == 0:
        return False
    avg_len = float(s_str.str.len().mean())
    if not (s_str.nunique() >= 10 and 6.0 <= avg_len <= 32.0):
        return False
    samp = s_str.iloc[: min(256, len(s_str))]
    if float(samp.str.contains(r"[-/:]", regex=True).mean()) < 0.80:
        return False
    if float(pd.to_numeric(samp, errors="coerce").notna().mean()) >= 0.25:
        return False
    try:
        parsed = pd.to_datetime(samp, errors="coerce", format="mixed")
    except Exception:
        return False
    return float(parsed.notna().mean()) >= 0.85


def _decategorize_date_strings(X):
    """Hand categorical date-string columns to Zitra as plain strings.

    Zitra parses such columns itself, but on a pandas Categorical
    ``pd.to_datetime`` returns a Categorical of datetimes whose
    ``astype("int64")`` raises (e.g. the ``date`` column of PRODUCTIVITY).
    """
    if not isinstance(X, pd.DataFrame):
        return X
    cols = [
        c for c in X.columns
        if isinstance(X[c].dtype, pd.CategoricalDtype) and _is_zitra_date_string(X[c])
    ]
    if not cols:
        return X
    X = X.copy()
    for c in cols:
        X[c] = X[c].astype(object)
    return X


def _load_zitra_tab_class(repo_id: str, revision: str | None = None):
    """Download (or reuse cached) ``tomcupr/Zitra-Tab-3.5`` snapshot and import ``ZitraTab``."""
    from huggingface_hub import snapshot_download

    snap_dir = Path(
        snapshot_download(
            repo_id=repo_id,
            revision=revision,
            ignore_patterns=["assets/*", "*.png", "*.gif"],
        )
    )
    if str(snap_dir) not in sys.path:
        sys.path.insert(0, str(snap_dir))
    mod_path = snap_dir / "zitra_tab.py"
    spec = importlib.util.spec_from_file_location("zitra_tab_hf", mod_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load zitra_tab.py from {snap_dir}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["zitra_tab_hf"] = mod
    spec.loader.exec_module(mod)
    return mod.ZitraTab, snap_dir


class ZitraTabWrapper(ProbabilisticWrapper):
    """Probabilistic regression adapter for Zitra-Tab-3.5.

    Weights & code: https://huggingface.co/tomcupr/Zitra-Tab-3.5
    """

    supports_categorical = True

    def __init__(
        self,
        *,
        repo_id: str = "tomcupr/Zitra-Tab-3.5",
        revision: str | None = None,
        preset: str = "frontier",
        device: str = "cuda",
        random_state: int = 42,
        weights_root: str | None = None,
    ) -> None:
        self.repo_id = repo_id
        self.revision = revision
        self.preset = preset
        self.device = device
        self.random_state = int(random_state)
        self.weights_root = weights_root
        self._model = None
        self._last_x_id: int | None = None
        self._last_quantiles: np.ndarray | None = None

    def fit(self, X, y) -> "ZitraTabWrapper":
        y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
        valid = np.isfinite(y_arr)
        if not valid.all():
            X = X.iloc[valid] if hasattr(X, "iloc") else np.asarray(X)[valid]
            y_arr = y_arr[valid]
        self._set_train_range(y_arr)
        X_clean = _decategorize_date_strings(_coerce_datetime_columns(X))

        ZitraTab, snap_dir = _load_zitra_tab_class(self.repo_id, self.revision)
        self._model = ZitraTab.from_pretrained(
            snap_dir,
            task="regression",
            preset=self.preset,
            eval_metric="crps",
            device=self.device,
            seed=self.random_state,
            weights_root=self.weights_root,
        )
        self._model.fit(X_clean, y_arr)
        self._last_x_id = None
        self._last_quantiles = None
        return self

    def _predict_quantiles(self, X) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("Call fit(X, y) before predict.")
        x_id = id(X)
        if self._last_quantiles is not None and self._last_x_id == x_id:
            return self._last_quantiles
        X_clean = _decategorize_date_strings(_coerce_datetime_columns(X))
        q = np.asarray(self._model.predict_quantiles(X_clean), dtype=np.float64)
        self._last_quantiles = q
        self._last_x_id = x_id
        return q

    def predict(self, X) -> np.ndarray:
        q = self._predict_quantiles(X)
        levels = np.asarray(self._model.q_levels, dtype=np.float64)
        if self._model.last_point_pred is not None:
            return np.asarray(self._model.last_point_pred, dtype=np.float64)
        return np.asarray(
            [np.interp(0.5, levels, row) for row in q], dtype=np.float64
        )

    def predict_distribution(self, X) -> DistributionPrediction:
        q = self._predict_quantiles(X)
        levels = np.asarray(self._model.q_levels, dtype=np.float64)
        return quantiles_to_distribution(
            q, levels, train_range=self._y_train_range
        )
