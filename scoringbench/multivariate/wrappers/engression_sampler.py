"""Engression multivariate wrapper for ScoringBench.

Native joint sampler: one network ``g(x, eps)`` with Gaussian noise ``eps`` outputs the whole
``d``-dimensional target vector and is trained with the energy score on the joint target.

Shen & Meinshausen. "Engression: Extrapolation through the Lens of Distributional Regression."
JRSS-B 2024. arXiv:2307.00835. Package: ``pip install engression``.
"""

from __future__ import annotations

import numpy as np

from ..config import N_DRAWS, SEED
from .base import as_2d_features, as_2d_targets
from .sample_based import SampleBasedWrapper


class EngressionMultiOutputWrapper(SampleBasedWrapper):
    """Joint conditional sampler from an engression network.

    The training settings are those of the package's README example. The function defaults
    (``lr=1e-4``, 500 full-batch steps) underfit at benchmark sample sizes.
    """

    def __init__(
        self,
        lr: float = 0.01,
        num_epochs: int = 500,
        batch_size: int = 1000,
        n_draws: int = int(N_DRAWS),
        random_state: int = int(SEED),
        device: str | None = None,
    ):
        self.lr = float(lr)
        self.num_epochs = int(num_epochs)
        self.batch_size = int(batch_size)
        self.random_state = int(random_state)
        self.device = device
        self.N_SAMPLES = int(n_draws)
        self.SAMPLE_CHUNK = int(n_draws)
        self._model = None
        self._draw_offset = 0

    def _fork_rng(self):
        """Isolate the global torch RNG, the only one engression draws from."""
        import torch

        return torch.random.fork_rng(
            devices=[torch.cuda.current_device()] if self._device == "cuda" else [])

    def _scale_X(self, X) -> np.ndarray:
        X = np.nan_to_num(as_2d_features(X), nan=0.0, posinf=1e7, neginf=-1e7)
        return (X[:, self._keep] - self._x_mean) / self._x_std

    def fit(self, X, Y) -> "EngressionMultiOutputWrapper":
        import torch
        from engression import engression

        self._device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        X = np.nan_to_num(as_2d_features(X), nan=0.0, posinf=1e7, neginf=-1e7)
        Y = as_2d_targets(Y)
        valid = np.isfinite(Y).all(axis=1)
        X, Y = X[valid], Y[valid]
        if len(Y) == 0:
            raise ValueError("No valid (finite) training samples after sanitization")

        # The package standardizes in float32, where a constant column can get a tiny nonzero std
        # and a large offset loses precision. Do the same scaling here in float64.
        self._keep = np.ptp(X, axis=0) > 0
        self._x_mean = X[:, self._keep].mean(axis=0)
        self._x_std = X[:, self._keep].std(axis=0)
        self._y_mean = Y.mean(axis=0)
        self._y_std = np.where(np.ptp(Y, axis=0) > 0, Y.std(axis=0), 1.0)
        Xs, Ys = self._scale_X(X), (Y - self._y_mean) / self._y_std

        with self._fork_rng():
            torch.manual_seed(self.random_state)
            self._model = engression(
                Xs, Ys, lr=self.lr, num_epochs=self.num_epochs, batch_size=self.batch_size,
                standardize=False, verbose=False, device=self._device)
        return self

    def _draw_samples(self, X, n_samples: int) -> np.ndarray:
        import torch

        if self._model is None:
            raise RuntimeError("EngressionMultiOutputWrapper must be fit before sampling.")
        Xs = self._scale_X(X)
        with self._fork_rng():
            torch.manual_seed(self.random_state + 1 + self._draw_offset)
            out = self._model.sample(Xs, sample_size=int(n_samples)).cpu().numpy()
        self._draw_offset += int(n_samples)
        # engression returns (n_test, d, n), and drops the last axis for n = 1.
        out = out.reshape(len(Xs), len(self._y_mean), int(n_samples)).transpose(0, 2, 1)
        return out.astype(np.float64) * self._y_std + self._y_mean

    def _collect_samples(self, X) -> np.ndarray:
        self._draw_offset = 0
        return super()._collect_samples(X)
