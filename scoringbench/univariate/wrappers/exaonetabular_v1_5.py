"""EXAONE Tabular v1.5 regressor wrapper for ScoringBench.

The v1.5 regression head predicts 999 quantiles per row and member. The public
``EXAONETabularRegressor.predict`` averages each member's quantiles to a point,
then averages members and groups. ``predict_distribution`` runs the same fitted
forward pass but keeps the quantile bank: each member's quantiles are mapped
back to the target scale, sorted (members with a negative target sign return
them in reverse order) and averaged across members and groups. The mean of that
averaged quantile function equals the library point estimate.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, Sequence

import numpy as np
import pandas as pd

from .base import DistributionPrediction, ProbabilisticWrapper
from .quantile_based import quantiles_to_distribution

N_QUANTILES = 999
# The head is trained on the levels k / (N + 1), k = 1..N.
QUANTILE_LEVELS = np.arange(1, N_QUANTILES + 1, dtype=np.float64) / (N_QUANTILES + 1)


def _assemble_quantiles(scores, transforms: Sequence, first_row: int = 0) -> np.ndarray:
    """Return the member-averaged (rows, 999) quantile bank on the target scale."""
    host = scores.detach().cpu().numpy().astype(np.float64)
    for values, transform in zip(host, transforms, strict=True):
        transform.invert(values)
    if not np.isfinite(host).all():
        raise FloatingPointError(f"non-finite regression quantiles from row {first_row}")
    return np.sort(host, axis=2).mean(axis=0)


@contextmanager
def _keep_quantiles() -> Iterator[None]:
    """Make the library assemble quantile banks instead of point estimates."""
    from exaonetabular._inference import assemble

    original = assemble.assemble_regression
    assemble.assemble_regression = _assemble_quantiles
    try:
        yield
    finally:
        assemble.assemble_regression = original


class EXAONETabularV15Wrapper(ProbabilisticWrapper):
    """EXAONE Tabular v1.5 in-context regressor with its 999-quantile head.

    LG AI Research, "EXAONE Tabular" (2026).
    Code: https://github.com/LGAI-Research/EXAONE-Tabular (branch ``v1.5``).
    Weights: https://huggingface.co/LG-AI-Research/EXAONE-Tabular (non-commercial license).

    ``preset`` is ``"base"`` (32 members in two groups) or ``"fast"`` (one member).
    Requires a CUDA device.
    """

    supports_categorical = True  # the library encodes pandas category columns itself

    def __init__(self, *, preset: str = "base", device: str = "cuda:0"):
        self.preset = preset
        self.device = device
        self._model = None

    def fit(self, X, y) -> "EXAONETabularV15Wrapper":
        from exaonetabular import EXAONETabularRegressor

        y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
        self._set_train_range(y_arr)
        if self._model is None:
            self._model = EXAONETabularRegressor(preset=self.preset, device=self.device)
        self._model.fit(pd.DataFrame(X), y_arr)
        return self

    def predict(self, X) -> np.ndarray:
        return np.asarray(self._model.predict(pd.DataFrame(X)), dtype=np.float64)

    def predict_distribution(self, X) -> DistributionPrediction:
        frame, predictor = self._model._query(pd.DataFrame(X))
        with _keep_quantiles():
            q = predictor.predict(frame)
        return quantiles_to_distribution(q, QUANTILE_LEVELS, train_range=self._y_train_range)
