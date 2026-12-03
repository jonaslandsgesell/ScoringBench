"""TabPFN API wrapper (``tabpfn-client``) for ScoringBench.

Serves TabPFN models that are only available through Prior Labs' hosted API,
e.g. TabPFN-4 (``model_path="v4_default"``), whose weights are not released.
"""

from __future__ import annotations

import os

import numpy as np

from .base import DistributionPrediction, ProbabilisticWrapper


class TabPFNClientWrapper(ProbabilisticWrapper):
    """TabPFN served through the Prior Labs API, with its native bar distribution.

    The predictive distribution is TabPFN's bar-distribution output
    (``predict(X, output_type="full")``: per-row ``logits`` over one shared set
    of ``borders``), so it is grid-native, the same as the local
    :class:`TabPFNWrapper`.

    Model: TabPFN-4, Prior Labs (2026), https://priorlabs.ai/blog-posts/tabpfn-4
    Client: https://github.com/PriorLabs/tabpfn-client (Apache-2.0); the model
    itself is proprietary and API-only.

    Authentication: set the ``TABPFN_TOKEN`` environment variable, or pass
    ``access_token``. Every fit/predict uses API credits.

    Parameters
    ----------
    model_path : str
        Server model identifier. Pin it (default ``"v4_default"``) so results
        do not drift when the server's default model changes.
    access_token : str | None
        API token; defaults to the ``TABPFN_TOKEN`` environment variable.
    **kwargs
        Forwarded to ``tabpfn_client.TabPFNRegressor`` (e.g. ``n_estimators``).
    """

    # The client forwards categorical_features_indices to the server.
    supports_categorical = True

    def __init__(self, model_path: str = "v4_default", access_token: str | None = None, **kwargs):
        super().__init__()
        self.model_path = model_path
        self._access_token = access_token
        self.kwargs = kwargs
        self._model = None

    def _build_model(self, categorical_features_indices=None):
        import tabpfn_client
        from tabpfn_client import TabPFNRegressor

        token = self._access_token or os.environ.get("TABPFN_TOKEN")
        if not token:
            raise RuntimeError(
                "TabPFNClientWrapper needs an API token: set TABPFN_TOKEN "
                "(create one at https://platform.priorlabs.ai/account/api-keys)."
            )
        tabpfn_client.set_access_token(token)
        kwargs = dict(self.kwargs)
        kwargs.setdefault("categorical_features_indices", categorical_features_indices)
        return TabPFNRegressor(model_path=self.model_path, **kwargs)

    def fit(self, X, y) -> "TabPFNClientWrapper":
        self._set_train_range(y)
        cat_idx = None
        if hasattr(X, "dtypes"):
            cat_idx = [i for i, d in enumerate(X.dtypes) if d == "category"] or None
        self._model = self._build_model(cat_idx)
        self._model.fit(X, np.asarray(y, dtype=float))
        return self

    def predict(self, X) -> np.ndarray:
        return self.predict_distribution(X).mean

    def predict_distribution(self, X) -> DistributionPrediction:
        full = self._model.predict(X, output_type="full")

        # Bars outside a row's support come back as -inf (the client restores them).
        logits = np.asarray(full["logits"], dtype=np.float64)      # (n, n_bins)
        bin_edges = np.asarray(full["borders"], dtype=np.float64)  # (n_bins+1,)
        bin_midpoints = (bin_edges[:-1] + bin_edges[1:]) / 2

        logits = logits - logits.max(axis=-1, keepdims=True)
        probas = np.exp(logits)
        probas /= probas.sum(axis=-1, keepdims=True)
        mean = probas @ bin_midpoints

        return DistributionPrediction(
            probas=probas,
            bin_edges=bin_edges,
            bin_midpoints=bin_midpoints,
            mean=mean,
            train_range=self._y_train_range,
            is_grid_native=True,
        )
