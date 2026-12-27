"""NGBoost multivariate-normal wrapper for ScoringBench.

Natural-gradient boosting (Duan et al. 2020, O'Malley et al. 2021) of a Gaussian
``N(mu(x), Sigma(x))``: one tree per round for each of the ``d (d + 3) / 2``
parameters, the mean and the Cholesky factor ``L`` of the precision
``Sigma^-1 = L L^T``.  The dependence between targets is ``Sigma(x)``, so it
varies with ``x`` but is always elliptical.
"""

from __future__ import annotations

import numpy as np

from ..config import N_DRAWS, SEED
from .base import as_2d_features, as_2d_targets
from .sample_based import SampleBasedWrapper


class NGBoostMVNMultiOutputWrapper(SampleBasedWrapper):
    """Joint Gaussian sampler with NGBoost-predicted mean and precision.

    ``n_estimators`` and ``learning_rate`` are the package defaults.  A
    ``validation_fraction`` share of the training rows selects the number of
    rounds: fitting stops after ``early_stopping_rounds`` rounds without
    improvement, and sampling uses the round with the lowest validation loss.
    """

    def __init__(
        self,
        n_estimators: int = 500,
        learning_rate: float = 0.01,
        validation_fraction: float = 0.1,
        early_stopping_rounds: int = 50,
        n_draws: int = int(N_DRAWS),
        sample_chunk: int = int(N_DRAWS),
        random_state: int = int(SEED),
    ):
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.validation_fraction = float(validation_fraction)
        self.early_stopping_rounds = int(early_stopping_rounds)
        self.random_state = int(random_state)

        self.N_SAMPLES = int(n_draws)
        self.SAMPLE_CHUNK = int(sample_chunk)

        self._model = None
        # Gives each chunk of one predict_ensemble call its own RNG stream.
        self._draw_offset: int = 0

    @staticmethod
    def _sanitize_X(X) -> np.ndarray:
        return np.nan_to_num(as_2d_features(X), nan=0.0, posinf=1e7, neginf=-1e7)

    def fit(self, X, Y) -> "NGBoostMVNMultiOutputWrapper":
        from ngboost import NGBRegressor
        from ngboost.distns import MultivariateNormal
        from sklearn.model_selection import train_test_split

        X, Y = self._sanitize_X(X), as_2d_targets(Y)
        valid = np.isfinite(Y).all(axis=1)
        X_tr, X_val, Y_tr, Y_val = train_test_split(
            X[valid], Y[valid],
            test_size=self.validation_fraction, random_state=self.random_state)

        self._model = NGBRegressor(
            Dist=MultivariateNormal(Y.shape[1]),
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            verbose=False,
            random_state=self.random_state,
        ).fit(X_tr, Y_tr, X_val=X_val, Y_val=Y_val,
              early_stopping_rounds=self.early_stopping_rounds)
        return self

    def _draw_samples(self, X, n_samples: int) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("NGBoostMVNMultiOutputWrapper must be fit before sampling.")
        # pred_dist uses every fitted round unless max_iter is given.
        dist = self._model.pred_dist(
            self._sanitize_X(X), max_iter=self._model.best_val_loss_itr + 1)

        rng = np.random.default_rng(self.random_state + 1 + self._draw_offset)
        self._draw_offset += int(n_samples)
        n_test, d = dist.loc.shape
        z = rng.standard_normal((n_test, d, int(n_samples)))
        # Solving L^T e = z gives Cov(e) = (L L^T)^-1 and, unlike dist.rv(), does
        # not invert the ill-conditioned precision of near-deterministic targets.
        noise = np.linalg.solve(np.swapaxes(dist.L, 1, 2), z)
        return dist.loc[:, None, :] + np.swapaxes(noise, 1, 2)

    def _collect_samples(self, X) -> np.ndarray:
        self._draw_offset = 0
        return super()._collect_samples(X)
