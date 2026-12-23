"""TabPOINT regressor wrapper for ScoringBench.

TabPOINT predicts a row as a weighted mean of the training targets: every view of
the table gives one set of weights over the training rows. The package turns the
same weights into a predictive distribution without training
(``TabPOINTRegressor.predict_quantiles``): the candidates are weighted empirical
distributions of the training targets and of their held-out residuals, the shape
and the width are chosen once per fitted table by CRPS on held-out training rows,
and 999 quantiles per row are returned. No target of a test row is used.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .base import DistributionPrediction, ProbabilisticWrapper
from .quantile_based import quantiles_to_distribution

N_QUANTILES = 999
# The package's levels: 0.001, 0.002, ..., 0.999.
QUANTILE_LEVELS = np.linspace(0.001, 0.999, N_QUANTILES)
# Set to 1 to run on a GPU without FlashAttention-4 (PyTorch's own attention kernel: the same
# predictions up to half-precision rounding, slower on long tables).
ALLOW_PLAIN_ATTENTION_ENV = "TABPOINT_ALLOW_PLAIN_ATTENTION"


class TabPOINTWrapper(ProbabilisticWrapper):
    """TabPOINT in-context regressor with its training-free predictive distribution.

    RGK Lab, University of Toronto (2026).
    Code: https://github.com/rgklab/tabpoint (PolyForm Noncommercial License 1.0.0).
    Weights: https://huggingface.co/kingofabs/tabpoint (gated, CC BY-NC 4.0), read at the
    commit pinned in the package; ``TABPOINT_CHECKPOINT`` names a local folder instead.

    One fixed protocol without hyperparameters. Requires a CUDA device and FlashAttention-4
    (``flash-attn-4``, the package's ``fast`` extra). On the same GPU type and package versions a
    rerun gives the same scores bit for bit, in any dataset order; another GPU type or attention
    kernel changes the half-precision rounding.
    """

    supports_categorical = True  # the package ranks the values of pandas category columns itself

    def __init__(self, *, device: str = "cuda:0"):
        self.device = device
        self._model = None

    def fit(self, X, y) -> "TabPOINTWrapper":
        import tabpoint
        from tabpoint import TabPOINTRegressor

        y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
        self._set_train_range(y_arr)
        # FlashAttention-4 on, torch.compile off: a compiled round rounds differently depending on
        # which table was compiled first in the process (or in a shared compile cache), so a rerun
        # in another dataset order would not reproduce the scores bit for bit. The uncompiled path
        # does not depend on what ran before.
        tabpoint.set_speed_options(compile=False, flash_attention_from=2048)
        state = tabpoint.speed_status()["flash_attention"]
        if str(self.device).startswith("cuda") and state != "on" and os.environ.get(ALLOW_PLAIN_ATTENTION_ENV) != "1":
            raise RuntimeError(
                f"TabPOINT: FlashAttention-4 is {state} in this environment. Install flash-attn-4 "
                f"(pip install --pre flash-attn-4), or set {ALLOW_PLAIN_ATTENTION_ENV}=1 to run on "
                "PyTorch's own attention kernel (the same predictions up to half-precision rounding)."
            )
        self._model = TabPOINTRegressor(device=self.device).fit(pd.DataFrame(X), y_arr)
        return self

    def predict(self, X) -> np.ndarray:
        return np.asarray(self._model.predict(pd.DataFrame(X)), dtype=np.float64)

    def predict_distribution(self, X) -> DistributionPrediction:
        q = self._model.predict_quantiles(pd.DataFrame(X))
        return quantiles_to_distribution(q, QUANTILE_LEVELS, train_range=self._y_train_range)
