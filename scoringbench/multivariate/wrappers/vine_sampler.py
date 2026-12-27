"""Vine copula on the joint ``[Y, X]``, sampled conditionally on ``X = x``.

``pyvinecopulib`` fits kernel margins and one simplified R-vine on all targets
and features. By Bayes' rule ``p(y | x)`` is ``p(y)`` reweighted by
``c(u_y, u_x) / c(u_y)``, so a draw is a bootstrap of the training targets with
the weights ``w_i(x) ~ c(F(Y_i), F(x)) / c(F(Y_i))`` (Nagler & Vatter 2024,
"Solving estimating equations with copulas").

The structure keeps ``Y`` as a self-contained sub-vine, with the features
attached to it. This makes ``c(u_y)`` available in closed form. It also lets the
dependence among the targets vary with ``x``: a simplified vine with ``X`` as the
sub-vine ends in a copula of ``Y | X`` that is the same for every ``x``.
"""

from __future__ import annotations

import numpy as np
import torch
from joblib import cpu_count

from ..config import N_DRAWS, SEED
from .base import as_2d_features, as_2d_targets
from .sample_based import SampleBasedWrapper


class VineMultiOutputWrapper(SampleBasedWrapper):
    """Native multivariate sampler from one vine copula on ``[Y, X]``.

    The TLL pair copulas and ``trunc_lvl`` follow the defaults of
    ``pyvinecopulib.sklearn.VineRegressor``. The vine is fitted on the CPU and
    evaluated in torch, on a GPU when there is one.
    """

    #: Test rows evaluated together; each one costs a density per training row.
    TEST_CHUNK = 50

    def __init__(
        self,
        trunc_lvl: int = 20,
        n_draws: int = int(N_DRAWS),
        random_state: int = int(SEED),
    ):
        self.trunc_lvl = int(trunc_lvl)
        self.random_state = int(random_state)
        self.N_SAMPLES = self.SAMPLE_CHUNK = int(n_draws)
        self._device = "cuda" if torch.cuda.is_available() else "cpu"

    def fit(self, X, Y) -> "VineMultiOutputWrapper":
        import pyvinecopulib as pv
        from pyvinecopulib.torch import TorchVinecop

        X, Y = as_2d_features(X), as_2d_targets(Y)
        self._varying = np.ptp(X, axis=0) > 0  # Kde1d cannot fit a constant
        X = X[:, self._varying]
        d = Y.shape[1]
        controls = pv.FitControlsVinecop(
            family_set=[pv.BicopFamily.tll],
            trunc_lvl=self.trunc_lvl,
            num_threads=cpu_count(),
        )
        controls.conditioning_set = list(range(1, d + 1))
        joint = pv.Vinedist.from_data(np.column_stack([Y, X]), controls)

        self._vine = TorchVinecop.from_vinecop(joint.vinecop, device=self._device)
        self._x_margins = joint.margins[d:]
        self._Y_train = Y
        self._u_y = np.column_stack([m.cdf(y) for m, y in zip(joint.margins, Y.T)])
        self._log_c_y = _leading_sub_vine(joint.vinecop, d).logpdf(self._u_y)
        return self

    def _weights(self, X: np.ndarray) -> np.ndarray:
        """Bootstrap weights of the training rows, ``(n_test, n_train)``."""
        X = X[:, self._varying]
        U = np.column_stack([m.cdf(x) for m, x in zip(self._x_margins, X.T)])
        u_x, u_y, log_c_y = (
            torch.as_tensor(a, dtype=torch.float64, device=self._device)
            for a in (U, self._u_y, self._log_c_y)
        )
        n_train = len(u_y)
        W = []
        with torch.no_grad():
            for u in u_x.split(self.TEST_CHUNK):
                pairs = torch.cat(
                    [u_y.repeat(len(u), 1), u.repeat_interleave(n_train, dim=0)], dim=1
                )
                log_c = self._vine.logpdf(pairs).reshape(len(u), n_train)
                W.append(torch.softmax(log_c - log_c_y, dim=1).cpu().numpy())
        return np.concatenate(W)

    def _collect_samples(self, X) -> np.ndarray:
        # The weights dominate the cost, so all chunks and top-up draws share them.
        self._W = self._weights(as_2d_features(X))
        self._draw_offset = 0
        return super()._collect_samples(X)

    def _draw_samples(self, X, n_samples: int) -> np.ndarray:
        rng = np.random.default_rng([self.random_state, self._draw_offset])
        self._draw_offset += n_samples
        return self._Y_train[
            np.array([rng.choice(len(w), n_samples, p=w) for w in self._W])
        ]


def _leading_sub_vine(vine, d: int):
    """Marginal vine of variables ``1..d``, which must be the tail of the order."""
    import pyvinecopulib as pv

    p = vine.dim - d
    pairs = [tree[p:] for tree in vine.pair_copulas[: d - 1]]
    return pv.Vinecop.from_structure(matrix=vine.matrix[:d, p:], pair_copulas=pairs)
