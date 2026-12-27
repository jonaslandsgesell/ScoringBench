"""Multitask Deep Sigma Point Process (DSPP) wrapper, built on GPyTorch.

A two-layer variational GP whose hidden layer is propagated through ``Q``
learned quadrature sites. The predictive law of a row is a mixture of ``Q``
Gaussians. Each component is independent across targets; the sites are shared by
all targets, so the cross-target dependence, including its change with ``x``,
comes from the component means that the model learns.

The layers follow GPyTorch's DSPP notebook. The multitask form and the training
schedule follow its multitask deep GP notebook.

Reference: Jankowiak, Pleiss & Gardner, "Deep Sigma Point Processes", UAI 2020,
arXiv:2002.09112. Package: ``pip install gpytorch`` (MIT).
"""

from __future__ import annotations

import numpy as np
import torch

from ..config import N_DRAWS, SEED
from .base import as_2d_features, as_2d_targets
from .sample_based import SampleBasedWrapper


def _build_dspp(inducing: torch.Tensor, d: int, hidden_dim: int, n_sites: int) -> torch.nn.Module:
    from gpytorch.distributions import MultivariateNormal
    from gpytorch.kernels import MaternKernel, ScaleKernel
    from gpytorch.likelihoods import MultitaskGaussianLikelihood
    from gpytorch.means import ConstantMean, LinearMean
    from gpytorch.models.deep_gps.dspp import DSPP, DSPPLayer
    from gpytorch.variational import MeanFieldVariationalDistribution, VariationalStrategy

    class Layer(DSPPLayer):
        def __init__(self, points: torch.Tensor, linear_mean: bool):
            out_dims, n_inducing, in_dims = points.shape
            batch = torch.Size([out_dims])
            strategy = VariationalStrategy(
                self, points, MeanFieldVariationalDistribution(n_inducing, batch_shape=batch),
                learn_inducing_locations=True)
            super().__init__(strategy, in_dims, out_dims, n_sites)
            self.mean_module = (LinearMean(in_dims, batch_shape=batch) if linear_mean
                                else ConstantMean(batch_shape=batch))
            self.covar_module = ScaleKernel(
                MaternKernel(batch_shape=batch, ard_num_dims=in_dims), batch_shape=batch)

        def forward(self, x: torch.Tensor) -> MultivariateNormal:
            return MultivariateNormal(self.mean_module(x), self.covar_module(x))

    class MultitaskDSPP(DSPP):
        def __init__(self):
            super().__init__(n_sites)
            points = inducing.expand(hidden_dim, -1, -1)
            self.hidden = Layer(points + 0.01 * torch.randn(points.shape), linear_mean=True)
            self.last = Layer(torch.randn(d, len(inducing), hidden_dim), linear_mean=False)
            self.likelihood = MultitaskGaussianLikelihood(num_tasks=d)

        def forward(self, x: torch.Tensor):
            return self.last(self.hidden(x))

    return MultitaskDSPP()


class DSPPMultiOutputWrapper(SampleBasedWrapper):
    """Native multivariate sampler from a two-layer multitask DSPP."""

    def __init__(
        self,
        n_sites: int = 8,
        hidden_dim: int = 3,
        n_inducing: int = 300,
        n_epochs: int = 200,
        lr: float = 0.1,
        n_draws: int = int(N_DRAWS),
        random_state: int = int(SEED),
        device: str | None = None,
    ):
        self.n_sites = int(n_sites)
        self.hidden_dim = int(hidden_dim)
        self.n_inducing = int(n_inducing)
        self.n_epochs = int(n_epochs)
        self.lr = float(lr)
        self.random_state = int(random_state)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.N_SAMPLES = self.SAMPLE_CHUNK = int(n_draws)
        self._model: torch.nn.Module | None = None
        self._draw_offset = 0

    @staticmethod
    def _sanitize_X(X) -> np.ndarray:
        return np.nan_to_num(as_2d_features(X), nan=0.0, posinf=1e7, neginf=-1e7)

    def _tx(self, X) -> torch.Tensor:
        Xs = np.clip((self._sanitize_X(X) - self._x_mu) / self._x_sd, -10, 10)
        return torch.as_tensor(Xs, dtype=torch.float32)

    def fit(self, X, Y) -> "DSPPMultiOutputWrapper":
        from gpytorch.mlls import DeepPredictiveLogLikelihood

        X, Y = self._sanitize_X(X), as_2d_targets(Y)
        valid = np.isfinite(Y).all(axis=1)
        X, Y = X[valid], Y[valid]
        if len(Y) == 0:
            raise ValueError("No valid (finite) training samples after sanitization")
        self._x_mu, self._x_sd = X.mean(0), X.std(0)
        self._x_sd[self._x_sd < 1e-12] = 1.0
        self._y_mu, self._y_sd = Y.mean(0), Y.std(0)
        self._y_sd[self._y_sd < 1e-12] = 1.0
        x = self._tx(X)
        y = torch.as_tensor((Y - self._y_mu) / self._y_sd, dtype=torch.float32, device=self.device)

        with torch.random.fork_rng():
            torch.manual_seed(self.random_state)
            inducing = x[torch.randperm(len(x))[:self.n_inducing]]
            model = _build_dspp(inducing, Y.shape[1], self.hidden_dim, self.n_sites).to(self.device)
        x = x.to(self.device)
        objective = DeepPredictiveLogLikelihood(model.likelihood, model, num_data=len(y))
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)
        model.train()
        for _ in range(self.n_epochs):
            optimizer.zero_grad()
            loss = -objective(model(x), y)
            loss.backward()
            optimizer.step()
        self._model = model.eval()
        return self

    def _draw_samples(self, X, n_samples: int) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("DSPPMultiOutputWrapper must be fit before sampling.")
        with torch.no_grad():
            pred = self._model.likelihood(self._model(self._tx(X).to(self.device)))
            mean = pred.mean.double().cpu().numpy()             # (n_sites, n_test, d)
            sd = pred.variance.double().sqrt().cpu().numpy()
            weights = self._model.quad_weights.double().exp().cpu().numpy()

        rng = np.random.default_rng(self.random_state + 1 + self._draw_offset)
        self._draw_offset += int(n_samples)
        rows = np.arange(mean.shape[1])[:, None]
        # One site per draw, shared by all targets: this carries the dependence.
        site = rng.choice(self.n_sites, size=(mean.shape[1], int(n_samples)), p=weights / weights.sum())
        mu, sigma = mean[site, rows], sd[site, rows]            # (n_test, n_samples, d)
        return (mu + sigma * rng.standard_normal(mu.shape)) * self._y_sd + self._y_mu

    def _collect_samples(self, X) -> np.ndarray:
        # Reset per call: predict_ensemble is reproducible, its chunks stay distinct.
        self._draw_offset = 0
        return super()._collect_samples(X)
