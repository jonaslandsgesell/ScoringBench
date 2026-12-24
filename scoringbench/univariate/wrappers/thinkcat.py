"""Thinkcat-Small probabilistic regression wrapper for ScoringBench.

Thinkcat-Small is a synthetic-pretrained in-context tabular foundation model
(28.8M regression checkpoint).

- Package: ``thinkcat==1.0.2`` (PyPI), https://github.com/Thinkcat-Labs/Thinkcat (Apache-2.0)
- Weights: https://huggingface.co/Thinkcat-Labs/Thinkcat at commit
  ``4c3453c7486e9428a4e7a8ab4f9db71c59a2a890`` (the commit of tag ``v1.0.0``;
  Thinkcat Non-Commercial Model License v1.0)

The regression head predicts 999 quantiles at levels ``k / 1000`` for
``k = 1..999``. ``ThinkcatRegressor.predict(X, output_type="raw")`` directly
returns the aggregated 999-quantile bank on the original target scale, which is
converted into a :class:`DistributionPrediction` via
:func:`quantiles_to_distribution`. Default inference uses ``mode="default"``
(16 ensemble members, no tuning) with ``use_kv_cache=True`` so ``predict`` and
``predict_distribution`` reuse the encoded training context.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import DistributionPrediction, ProbabilisticWrapper
from .quantile_based import quantiles_to_distribution

HUB_REPO = "Thinkcat-Labs/Thinkcat"
HUB_REVISION = "4c3453c7486e9428a4e7a8ab4f9db71c59a2a890"  # tag v1.0.0
N_QUANTILES = 999
QUANTILE_LEVELS = np.arange(1, N_QUANTILES + 1, dtype=np.float64) / (N_QUANTILES + 1)

# (repo, revision, device) -> loaded ThinkcatModel in eval mode.
# Weights are read-only; caching avoids reloading from disk across folds.
_LOADED: dict[tuple[str, str, str], object] = {}


def _resolve_device(device: str | None) -> str:
    if device is not None and device != "auto":
        return str(device)
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _load(repo: str, revision: str, device: str):
    key = (repo, revision, device)
    if key not in _LOADED:
        from thinkcat import load_pretrained_model

        _LOADED[key] = load_pretrained_model(
            "regression",
            size="small",
            device=device,
            repo_id=repo,
            revision=revision,
        )
    return _LOADED[key]


class ThinkcatSmallWrapper(ProbabilisticWrapper):
    """Thinkcat-Small in-context regressor with its native 999-quantile head.

    Code: https://github.com/Thinkcat-Labs/Thinkcat (Apache-2.0).
    Weights: https://huggingface.co/Thinkcat-Labs/Thinkcat (non-commercial license).

    ``supports_categorical = True``: the benchmark passes ``category`` columns
    (mode-imputed per fold) and Thinkcat encodes them natively.
    """

    supports_categorical = True

    def __init__(
        self,
        *,
        mode: str | None = "default",
        n_estimators: int | None = None,
        max_context: int = 200_000,
        use_kv_cache: bool = True,
        repo: str = HUB_REPO,
        revision: str = HUB_REVISION,
        device: str = "auto",
        random_state: int = 0,
    ):
        self.mode = mode
        self.n_estimators = n_estimators
        self.max_context = max_context
        self.use_kv_cache = use_kv_cache
        self.repo = repo
        self.revision = revision
        self.device = device
        self.random_state = random_state
        self._reg = None

    def fit(self, X, y) -> "ThinkcatSmallWrapper":
        from thinkcat import ThinkcatRegressor

        y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
        self._set_train_range(y_arr)
        device = _resolve_device(self.device)
        network = _load(self.repo, self.revision, device)

        init_kwargs: dict = {
            "size": "small",
            "max_context": self.max_context,
            "use_kv_cache": self.use_kv_cache,
            "device": device,
            "random_state": self.random_state,
            "repo_id": self.repo,
            "revision": self.revision,
            "model": network,
        }
        if self.n_estimators is not None:
            init_kwargs["mode"] = None
            init_kwargs["n_estimators"] = self.n_estimators
        else:
            init_kwargs["mode"] = self.mode

        self._reg = ThinkcatRegressor(**init_kwargs)
        self._reg.fit(pd.DataFrame(X), y_arr)
        return self

    def predict(self, X) -> np.ndarray:
        if self._reg is None:
            raise RuntimeError("Call fit(X, y) before predict.")
        return np.asarray(
            self._reg.predict(pd.DataFrame(X), output_type="mean"),
            dtype=np.float64,
        ).reshape(-1)

    def predict_distribution(self, X) -> DistributionPrediction:
        if self._reg is None:
            raise RuntimeError("Call fit(X, y) before predict_distribution.")
        q = np.asarray(
            self._reg.predict(pd.DataFrame(X), output_type="raw"),
            dtype=np.float64,
        )
        if q.ndim != 2 or q.shape[1] != N_QUANTILES:
            raise ValueError(f"Expected ({len(X)}, {N_QUANTILES}) quantiles, got {q.shape}")
        if not np.isfinite(q).all():
            raise FloatingPointError("ThinkcatRegressor returned non-finite regression quantiles")
        q = np.sort(q, axis=1)
        return quantiles_to_distribution(q, QUANTILE_LEVELS, train_range=self._y_train_range)
