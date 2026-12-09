"""Super-Level-Set (SLS) regression turned into a conditional joint sampler.

SLS regression (Braun, Jordan & Bach 2026, "Super-Level-Set Regression:
Conditional Quantiles via Volume Minimization", arXiv:2605.06210) learns a
*frontier* ``G(x, y)`` whose sub-level set ``{y : G(x, y) <= q_tau(x)}`` is a
minimum-volume region of conditional coverage ``tau``.  The frontier used here
is the paper's flow-based Mahalanobis frontier (the ``K = 1`` case)::

    G(x, y) = || L(x) (T(y; x) - mu(x)) ||^2 ,

with ``T(.; x)`` a conditional *volume-preserving* flow (additive couplings),
``mu(x)`` a centre and ``L(x)`` a lower-triangular Cholesky factor normalised to
``det L = 1`` (so all scale lives in the threshold and the region volume is
``V_d * q^{d/2}``).  Training alternates

* pinball (quantile) updates of three heads ``log q_lo(x) <= log q_tau(x) <=
  log q_hi(x)`` on the detached score ``log G``, and
* a shape update minimising the log-volume ``(d/2) log G`` over the points whose
  score falls inside the window ``(q_lo, q_hi)`` — a window that shrinks around
  ``tau`` during training (after a warm start on all points).

This is an independent re-implementation of the method (the authors' code at
github.com/ElSacho/super_level_sets_regression carries no license).

From level sets to a sampler
----------------------------
SLS by itself returns a single region.  If the regions ``{G <= s}`` are density
*super-level sets* the law is determined by (i) the conditional law of the
score ``S = G(x, Y)`` and (ii) uniformity of ``Y`` on each level-set shell (the
density is constant there — layer-cake representation).  In the latent space
``z = T(y; x)`` the shells are ellipsoids, and ``T`` preserves volume, so::

    S ~ P(G(x, Y) | x)                      # score law, see below
    z = mu(x) + sqrt(S) L(x)^{-1} u ,  u ~ Unif(S^{d-1})
    y = T^{-1}(z; x)                        # exact inverse of the couplings

The score law is learned by a univariate conditional sampler (default TabICL)
fit on ``log G`` of a held-out split of the training rows, so it is not biased
by the shape network's in-sample fit.  The ellipsoid shells are exact for
elliptical laws; otherwise the flow bends them and the shell-uniformity is an
approximation (the sampler is the SLS-induced law, not a separately trained
density model).
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import N_DRAWS, SEED
from .base import as_2d_features, as_2d_targets
from .sample_based import SampleBasedWrapper


def _mlp(d_in: int, d_out: int, hidden: int, n_layers: int, dropout: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = d_in
    for _ in range(n_layers):
        layers += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(dropout)]
        d = hidden
    layers.append(nn.Linear(d, d_out))
    return nn.Sequential(*layers)


class _Coupling(nn.Module):
    """Conditional additive coupling ``z_b = y_b + t(y_a, x) - t(0, x)``.

    Additive => unit Jacobian (volume preserving).  Subtracting ``t(0, x)``
    removes the pure ``x``-translation, which ``mu(x)`` already models.
    """

    def __init__(self, d: int, p: int, flip: bool, hidden: int, dropout: float):
        super().__init__()
        self.d, self.flip = d, flip
        k = d // 2
        self.ia = torch.arange(k, d) if flip else torch.arange(0, k)
        self.ib = torch.arange(0, k) if flip else torch.arange(k, d)
        self.net = _mlp(len(self.ia) + p, len(self.ib), hidden, 2, dropout)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def _shift(self, ya, x):
        return self.net(torch.cat([ya, x], 1)) - self.net(torch.cat([torch.zeros_like(ya), x], 1))

    def forward(self, y, x):
        z = y.clone()
        z[:, self.ib] = y[:, self.ib] + self._shift(y[:, self.ia], x)
        return z

    def inverse(self, z, x):
        y = z.clone()
        y[:, self.ib] = z[:, self.ib] - self._shift(z[:, self.ia], x)
        return y


class _SLSNet(nn.Module):
    def __init__(self, p: int, d: int, hidden: int, n_layers: int, n_flow: int, dropout: float):
        super().__init__()
        self.d = d
        self.trunk = _mlp(p, hidden, hidden, n_layers, dropout)
        self.head_mu = nn.Linear(hidden, d)
        self.register_buffer("tril", torch.tril_indices(d, d), persistent=False)
        self.head_L = nn.Linear(hidden, self.tril.shape[1])
        with torch.no_grad():                         # start at L = I
            self.head_L.weight.mul_(0.01)
            self.head_L.bias.zero_()
            diag = self.tril[0] == self.tril[1]
            self.head_L.bias[diag] = math.log(math.e - 1.0)   # softplus^-1(1)
        self.flows = nn.ModuleList(
            [_Coupling(d, p, flip=bool(i % 2), hidden=hidden, dropout=dropout)
             for i in range(n_flow if d >= 2 else 0)]
        )
        # log-quantile heads (lo, tau, hi) of log G
        self.quant = _mlp(p, 3, hidden, 2, dropout)

    def shape(self, x):
        h = self.trunk(x)
        mu = self.head_mu(h)
        B = x.shape[0]
        L = torch.zeros(B, self.d, self.d, device=x.device, dtype=x.dtype)
        L[:, self.tril[0], self.tril[1]] = self.head_L(h)
        idx = torch.arange(self.d, device=x.device)
        diag = F.softplus(L[:, idx, idx]) + 1e-4
        L[:, idx, idx] = diag
        # normalise det L = 1: scale lives in the threshold
        L = L * torch.exp(-torch.log(diag).mean(1))[:, None, None]
        return mu, L

    def to_latent(self, y, x):
        z = y
        for f in self.flows:
            z = f(z, x)
        return z

    def from_latent(self, z, x):
        y = z
        for f in reversed(self.flows):
            y = f.inverse(y, x)
        return y

    def log_score(self, x, y):
        mu, L = self.shape(x)
        r = torch.bmm(L, (self.to_latent(y, x) - mu).unsqueeze(-1)).squeeze(-1)
        return torch.log((r ** 2).sum(1) + 1e-10)


def _pinball(pred, target, tau):
    diff = target - pred
    return torch.maximum(tau * diff, (tau - 1.0) * diff).mean()


def _default_score_sampler():
    from .tabicl_sampler import TabICLSampler

    return TabICLSampler()


class SLSMultiOutputWrapper(SampleBasedWrapper):
    """Native multivariate sampler induced by a Super-Level-Set regressor.

    Parameters
    ----------
    tau : float
        Coverage level of the learned super-level set (paper default 0.9).
    score_sampler_factory : callable
        Zero-arg factory of a univariate conditional sampler (``fit(X, y)``,
        ``sample(X, n, rng)``) for the law of ``log G(x, Y) | x``.
    score_fraction : float
        Fraction of the training rows held out to fit the score law.
    hidden, n_layers, n_flow_layers, dropout : network size.
    max_epochs, batch_size, lr, weight_decay, patience : optimisation.
    warm_steps, anneal_steps : warm start on all points, then the window
        ``(tau - lo, tau + hi)`` shrinks from ``(0.5, 0.2)`` to ``final_window``.
    """

    def __init__(
        self,
        tau: float = 0.9,
        score_sampler_factory: Callable[[], object] | None = None,
        score_fraction: float = 0.3,
        hidden: int = 128,
        n_layers: int = 2,
        n_flow_layers: int = 4,
        dropout: float = 0.1,
        max_epochs: int = 300,
        batch_size: int = 128,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        patience: int = 40,
        warm_steps: int = 500,
        anneal_steps: int = 2000,
        final_window: float = 0.05,
        n_draws: int = int(N_DRAWS),
        random_state: int = int(SEED),
        device: str | None = None,
    ):
        self.tau = float(tau)
        self.score_sampler_factory = score_sampler_factory or _default_score_sampler
        self.score_fraction = float(score_fraction)
        self.hidden, self.n_layers = int(hidden), int(n_layers)
        self.n_flow_layers, self.dropout = int(n_flow_layers), float(dropout)
        self.max_epochs, self.batch_size = int(max_epochs), int(batch_size)
        self.lr, self.weight_decay, self.patience = float(lr), float(weight_decay), int(patience)
        self.warm_steps, self.anneal_steps = int(warm_steps), int(anneal_steps)
        self.final_window = float(final_window)
        self.random_state = int(random_state)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.N_SAMPLES = int(n_draws)
        self.SAMPLE_CHUNK = int(n_draws)
        self._net: _SLSNet | None = None
        self._score = None
        self._draw_offset = 0

    # -- preprocessing --------------------------------------------------
    @staticmethod
    def _sanitize_X(X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        return np.nan_to_num(X, nan=0.0, posinf=1e7, neginf=-1e7)

    def _tx(self, X) -> torch.Tensor:
        Xs = (self._sanitize_X(as_2d_features(X)) - self._x_mu) / self._x_sd
        return torch.as_tensor(np.clip(Xs, -10, 10), dtype=torch.float32, device=self.device)

    def _window(self, step: int):
        if step < self._warm:
            return None
        t = min(1.0, (step - self._warm) / max(self._anneal, 1))
        lo = 0.5 + (self.final_window - 0.5) * t
        hi = 0.2 + (self.final_window - 0.2) * t
        return max(1e-3, self.tau - lo), min(1 - 1e-3, self.tau + hi)

    # -- fit ------------------------------------------------------------
    def fit(self, X, Y) -> "SLSMultiOutputWrapper":
        X = self._sanitize_X(as_2d_features(X))
        Y = as_2d_targets(Y)
        valid = np.isfinite(Y).all(axis=1)
        X, Y = X[valid], Y[valid]
        n, d = Y.shape
        self._d = d

        self._x_mu, self._x_sd = X.mean(0), X.std(0)
        self._x_sd[self._x_sd < 1e-12] = 1.0
        self._y_mu, self._y_sd = Y.mean(0), Y.std(0)
        self._y_sd[self._y_sd < 1e-12] = 1.0

        rng = np.random.default_rng(self.random_state)
        perm = rng.permutation(n)
        n_score = max(int(round(self.score_fraction * n)), min(n // 2, 50))
        i_score, i_shape = perm[:n_score], perm[n_score:]
        # 10% of the shape split for early stopping
        n_val = max(int(0.1 * len(i_shape)), min(len(i_shape) // 2, 20))
        i_val, i_tr = i_shape[:n_val], i_shape[n_val:]

        torch.manual_seed(self.random_state)
        Xt = self._tx(X)
        Yt = torch.as_tensor((Y - self._y_mu) / self._y_sd, dtype=torch.float32, device=self.device)
        net = _SLSNet(X.shape[1], d, self.hidden, self.n_layers, self.n_flow_layers, self.dropout).to(self.device)
        quant_params = list(net.quant.parameters())
        qids = {id(p) for p in quant_params}
        shape_params = [p for p in net.parameters() if id(p) not in qids]
        opt_q = torch.optim.AdamW(quant_params, lr=self.lr, weight_decay=self.weight_decay)
        opt_s = torch.optim.AdamW(shape_params, lr=self.lr, weight_decay=self.weight_decay)

        tr = torch.as_tensor(i_tr, device=self.device)
        Xv, Yv = Xt[i_val], Yt[i_val]
        gen = torch.Generator(device="cpu").manual_seed(self.random_state)
        best, best_state, bad, step = float("inf"), None, 0, 0
        # warm start + window annealing, capped to 20% / 50% of the step budget
        # so small datasets still finish annealing within max_epochs
        steps_per_epoch = max(1, math.ceil(len(i_tr) / self.batch_size))
        total = self.max_epochs * steps_per_epoch
        self._warm = min(self.warm_steps, int(0.2 * total))
        self._anneal = min(self.anneal_steps, int(0.5 * total))
        min_epochs = math.ceil((self._warm + self._anneal) / steps_per_epoch)

        for epoch in range(self.max_epochs):
            net.train()
            order = tr[torch.randperm(len(tr), generator=gen).to(self.device)]
            for b in range(0, len(order), self.batch_size):
                idx = order[b:b + self.batch_size]
                if len(idx) < 2:
                    continue
                xb, yb = Xt[idx], Yt[idx]
                # (1) quantile heads on the detached score
                logG = net.log_score(xb, yb).detach()
                win = self._window(step)
                lo_t, hi_t = win if win is not None else (max(1e-3, self.tau - 0.5), min(1 - 1e-3, self.tau + 0.2))
                q = net.quant(xb)
                loss_q = (_pinball(q[:, 0], logG, lo_t) + _pinball(q[:, 1], logG, self.tau)
                          + _pinball(q[:, 2], logG, hi_t))
                opt_q.zero_grad(); loss_q.backward(); opt_q.step()
                # (2) shape: log-volume of the points inside the window
                logG = net.log_score(xb, yb)
                if win is None:
                    loss_s = 0.5 * d * logG.mean()
                else:
                    with torch.no_grad():
                        qq = net.quant(xb)
                        lo_q, hi_q = torch.minimum(qq[:, 0], qq[:, 2]), torch.maximum(qq[:, 0], qq[:, 2])
                        m = ((logG > lo_q) & (logG < hi_q)).float()
                    loss_s = 0.5 * d * (m * logG).sum() / m.sum().clamp_min(1.0)
                opt_s.zero_grad(); loss_s.backward()
                torch.nn.utils.clip_grad_norm_(shape_params, 1.0)
                opt_s.step()
                step += 1

            # validation: calibrated log-volume of the tau-region
            net.eval()
            with torch.no_grad():
                logG = net.log_score(Xv, Yv)
                qt = net.quant(Xv)[:, 1]
                c = torch.quantile(logG - qt, self.tau)
                val = float((0.5 * d * (qt + c)).mean())
            if epoch < min_epochs:
                continue                      # window still annealing
            if val < best - 1e-4:
                best, bad = val, 0
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        self._net = net

        # score law on the held-out split
        with torch.no_grad():
            logG_s = net.log_score(Xt[i_score], Yt[i_score]).cpu().numpy().astype(np.float64)
        self._score = self.score_sampler_factory()
        self._score.fit(X[i_score], logG_s)
        return self

    # -- sampling -------------------------------------------------------
    @torch.no_grad()
    def _draw_samples(self, X, n_samples: int) -> np.ndarray:
        if self._net is None:
            raise RuntimeError("SLSMultiOutputWrapper must be fit before sampling.")
        Xraw = self._sanitize_X(as_2d_features(X))
        Xt = self._tx(Xraw)
        n_test, d, m = Xt.shape[0], self._d, int(n_samples)
        rng = np.random.default_rng(self.random_state + 1 + self._draw_offset)
        self._draw_offset += m

        logS = np.asarray(self._score.sample(Xraw, m, rng=rng), dtype=np.float64)   # (n_test, m)
        logS = np.clip(logS, -50.0, 50.0)
        out = np.empty((n_test, m, d), dtype=np.float64)
        rows = max(1, 400_000 // max(m, 1))
        for a in range(0, n_test, rows):
            xb = Xt[a:a + rows]
            nb = xb.shape[0]
            mu, L = self._net.shape(xb)
            Linv = torch.linalg.inv(L)
            u = torch.as_tensor(rng.standard_normal((nb, m, d)), dtype=torch.float32, device=self.device)
            u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            r = torch.as_tensor(np.exp(0.5 * logS[a:a + nb]), dtype=torch.float32, device=self.device)
            z = mu[:, None, :] + r[..., None] * torch.einsum("nij,nmj->nmi", Linv, u)
            y = self._net.from_latent(z.reshape(nb * m, d), xb.repeat_interleave(m, 0))
            out[a:a + nb] = y.reshape(nb, m, d).double().cpu().numpy()
        return out * self._y_sd + self._y_mu

    def _collect_samples(self, X) -> np.ndarray:
        self._draw_offset = 0
        return super()._collect_samples(X)

    # -- diagnostics ----------------------------------------------------
    @torch.no_grad()
    def region_contains(self, X, Y) -> np.ndarray:
        """Membership of ``Y`` in the (uncalibrated) tau-super-level set."""
        Xt = self._tx(X)
        Yt = torch.as_tensor((as_2d_targets(Y) - self._y_mu) / self._y_sd, dtype=torch.float32, device=self.device)
        return (self._net.log_score(Xt, Yt) <= self._net.quant(Xt)[:, 1]).cpu().numpy()
