"""TabSil 1.5 probabilistic regression wrapper for ScoringBench.

TabSil is a tabular foundation model (in-context learning on synthetic-prior pretraining; one set
of weights for classification and regression).

- Package: ``tabsil`` 0.2.2 (PyPI), https://github.com/Aiden-Jeon/tabsil (Apache-2.0)
- Weights: https://huggingface.co/aiden-jeon/tabsil-1-5 at commit
  ``dc1cdfafecbb6e0483309c3e7cf05f4b39777778`` (the commit of the tag ``v1.5``)

The regression head predicts quantiles per ensemble member; ``TabSilRegressor.predict_full``
turns them into bucket probabilities on the model's own regression borders (one common border
set for the ensemble, after each member's target power transform is mapped back) and averages
them over the members. That histogram is passed through ``DistributionPrediction.from_histogram``
as a grid-native head (like TabPFN's bar distribution): the borders and bucket probabilities
verbatim, no resampling. The mean is TabSil's own point prediction (``predict_full``'s mean, the
same as ``predict``). Default inference settings (8 members, no tuning).
"""

from __future__ import annotations

import numpy as np

from .base import DistributionPrediction, ProbabilisticWrapper

TABSIL_VERSION = "0.2.2"
HUB_REPO = "aiden-jeon/tabsil-1-5"
HUB_REVISION = "dc1cdfafecbb6e0483309c3e7cf05f4b39777778"  # tag v1.5

# (repo, revision) -> (model, regression borders). The weights are read-only; every fold builds a
# new regressor on them, so they are downloaded and loaded once per process.
_LOADED: dict = {}


def _load(repo: str, revision: str):
    if (repo, revision) not in _LOADED:
        from tabsil import from_pretrained

        _LOADED[(repo, revision)] = from_pretrained(repo, revision=revision, from_hub=True)
    return _LOADED[(repo, revision)]


class TabSilWrapper(ProbabilisticWrapper):
    """TabSil regression (``tabsil.TabSilRegressor``) on the pinned Hub weights.

    TabSil: a tabular foundation model, https://github.com/Aiden-Jeon/tabsil (Apache-2.0).
    ``supports_categorical = True``: the benchmark passes ``category`` columns (mode-imputed per
    fold) and TabSil encodes them itself.
    """

    supports_categorical = True

    def __init__(self, repo: str = HUB_REPO, revision: str = HUB_REVISION,
                 device: str = "auto", n_estimators: int | None = None):
        self.repo = repo
        self.revision = revision
        self.device = device
        self.n_estimators = n_estimators  # None: the inference settings saved with the weights
        self._reg = None

    def _device(self) -> str:
        if self.device != "auto":
            return self.device
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"

    def fit(self, X, y) -> "TabSilWrapper":
        from importlib.metadata import version

        from tabsil import TabSilRegressor

        installed = version("tabsil")
        if installed != TABSIL_VERSION:
            raise RuntimeError(
                f"tabsil_v1_5 requires tabsil=={TABSIL_VERSION} (installed {installed})"
            )
        y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
        self._set_train_range(y_arr)
        model, borders = _load(self.repo, self.revision)
        self._reg = TabSilRegressor(model, borders, n_estimators=self.n_estimators,
                                    device=self._device())
        self._reg.fit(X, y_arr)
        return self

    def predict(self, X) -> np.ndarray:
        if self._reg is None:
            raise RuntimeError("Call fit(X, y) before predict.")
        return np.asarray(self._reg.predict(X), dtype=np.float64).reshape(-1)

    def predict_distribution(self, X) -> DistributionPrediction:
        if self._reg is None:
            raise RuntimeError("Call fit(X, y) before predict_distribution.")
        import torch

        mean, log_probs, borders = self._reg.predict_full(X)
        probas = torch.exp(torch.as_tensor(log_probs, dtype=torch.float64)).numpy()
        probas = probas / probas.sum(axis=1, keepdims=True)
        edges = torch.as_tensor(borders, dtype=torch.float64).numpy()
        return DistributionPrediction.from_histogram(
            edges, probas, mean=np.asarray(mean, dtype=np.float64).reshape(-1),
            train_range=self._y_train_range, is_grid_native=True,
        )
