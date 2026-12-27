"""Fast check that dependence-aware wrappers reproduce cross-target coupling.

On a heteroscedastic Gaussian DGP with strong cross-target correlation
(``rho = 0.85``), every wrapper that claims to model the *joint* law must put
noticeably more correlation into its per-row draws than the ``independent``
baseline (whose draws are uncorrelated by construction), and must land within a
tolerance of the true ``rho``.  A second DGP with x-dependent correlation sign
checks the native joint samplers that can represent it.

Base samplers are the cheap linear-Gaussian ``_GaussGridSampler`` (no model
checkpoints), so the composed wrappers run in well under a second each; native
samplers use deliberately small configurations.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from scoringbench.multivariate.wrappers import (
    BaseSampler,
    ChainedMultiOutputWrapper,
    CopulaMultiOutputWrapper,
    IndependentMultiOutputWrapper,
    SLSMultiOutputWrapper,
    VineMultiOutputWrapper,
)

SEED = 0
N_DRAWS = 200
RHO = 0.85


@pytest.fixture(autouse=True)
def _disable_adaptive_topup(monkeypatch):
    from scoringbench.multivariate import config as _cfg

    monkeypatch.setattr(_cfg, "CONV_ENABLED", False)


class _GaussGridSampler(BaseSampler):
    """Linear-regression mean with a Gaussian CDF on a z-grid (cheap, CPU)."""

    def __init__(self):
        self._device = "cpu"

    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y, float).ravel()
        Xb = np.c_[np.ones(len(X)), X]
        self.beta, *_ = np.linalg.lstsq(Xb, y, rcond=None)
        self.sd = max((y - Xb @ self.beta).std(), 1e-3)
        return self

    def predict_mean(self, X):
        X = np.asarray(X, float)
        return np.c_[np.ones(len(X)), X] @ self.beta

    def _row_cdf_grid(self, X):
        mu = self.predict_mean(X)
        z = np.linspace(-4, 4, 81)
        cdfz = np.array([0.5 * (1 + math.erf(zi / math.sqrt(2))) for zi in z])
        return [cdfz.copy() for _ in mu], [mu[i] + self.sd * z for i in range(len(mu))]


def _dgp(rho_fn, n=1000, n_test=40, seed=SEED):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, size=(n + n_test, 2))
    rho = rho_fn(X)
    e1 = rng.standard_normal(len(X)); e2 = rng.standard_normal(len(X))
    s = 0.5 + 0.3 * np.abs(X[:, 0])
    Y = np.stack([X[:, 0] + s * e1,
                  -X[:, 1] + s * (rho * e1 + np.sqrt(1 - rho**2) * e2)], 1)
    return X[:n], Y[:n], X[n:], rho[n:]


def _row_corr(samples: np.ndarray) -> np.ndarray:
    a = samples[..., 0] - samples[..., 0].mean(1, keepdims=True)
    b = samples[..., 1] - samples[..., 1].mean(1, keepdims=True)
    return (a * b).mean(1) / (a.std(1) * b.std(1) + 1e-12)


def _corr_error(model, dgp) -> float:
    Xtr, Ytr, Xte, rho = dgp
    model.fit(Xtr, Ytr)
    s = model.predict_ensemble(Xte).samples
    assert s.shape == (len(Xte), N_DRAWS, 2) and np.isfinite(s).all()
    return float(np.abs(_row_corr(s) - rho).mean())


def _sls(**kw):
    return SLSMultiOutputWrapper(
        score_sampler_factory=_GaussGridSampler, hidden=64, n_flow_layers=2,
        max_epochs=60, warm_steps=150, anneal_steps=300, patience=15,
        n_draws=N_DRAWS, random_state=SEED, device="cpu", **kw)


def _drforest():
    pytest.importorskip("drforest")
    from scoringbench.multivariate.wrappers import DRForestMultiOutputWrapper

    return DRForestMultiOutputWrapper(n_estimators=200, min_samples_leaf=5,
                                      n_draws=N_DRAWS, random_state=SEED)


def _forest_diffusion():
    try:  # xgboost needs libomp; skip where it cannot load
        import ForestDiffusion  # noqa: F401
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"ForestDiffusion unavailable: {exc!s:.80}")
    from scoringbench.multivariate.wrappers import ForestDiffusionMultiOutputWrapper

    return ForestDiffusionMultiOutputWrapper(
        n_t=25, duplicate_K=50, diffusion_type="flow", n_estimators=50, max_depth=5,
        n_jobs=-1, n_draws=N_DRAWS, sample_chunk=N_DRAWS, random_state=SEED)


def _engression():
    pytest.importorskip("engression")
    from scoringbench.multivariate.wrappers import EngressionMultiOutputWrapper

    return EngressionMultiOutputWrapper(n_draws=N_DRAWS, random_state=SEED, device="cpu")


def _ngboost_mvn():
    pytest.importorskip("ngboost")
    from scoringbench.multivariate.wrappers import NGBoostMVNMultiOutputWrapper

    return NGBoostMVNMultiOutputWrapper(n_draws=N_DRAWS, random_state=SEED)


def _dspp():
    pytest.importorskip("gpytorch")
    from scoringbench.multivariate.wrappers import DSPPMultiOutputWrapper

    return DSPPMultiOutputWrapper(n_draws=N_DRAWS, random_state=SEED, device="cpu")


def _vine():
    pytest.importorskip("pyvinecopulib")
    return VineMultiOutputWrapper(n_draws=N_DRAWS, random_state=SEED)


COMPOSED = {
    "copula": lambda: CopulaMultiOutputWrapper(_GaussGridSampler, n_draws=N_DRAWS, seed=SEED),
    "chained": lambda: ChainedMultiOutputWrapper(_GaussGridSampler, n_draws=N_DRAWS, seed=SEED),
}
NATIVE = {"sls": _sls, "drforest": _drforest, "forest_diffusion": _forest_diffusion,
          "engression": _engression,
          "ngboost_mvn": _ngboost_mvn,
          "dspp": _dspp,
          "vine": _vine}


@pytest.fixture(scope="module")
def const_dgp():
    return _dgp(lambda X: np.full(len(X), RHO))


@pytest.fixture
def indep_error(const_dgp):
    return _corr_error(
        IndependentMultiOutputWrapper(_GaussGridSampler, n_draws=N_DRAWS, seed=SEED), const_dgp)


def test_independent_has_no_coupling(indep_error):
    # independent draws are uncorrelated: error ~= RHO
    assert indep_error > RHO - 0.1


@pytest.mark.parametrize("name", sorted({**COMPOSED, **NATIVE}))
def test_recovers_constant_coupling(name, const_dgp, indep_error):
    err = _corr_error({**COMPOSED, **NATIVE}[name](), const_dgp)
    assert err < 0.2, f"{name}: mean |corr - rho| = {err:.3f}"
    assert err < indep_error - 0.5, f"{name} not better than independent ({err:.3f} vs {indep_error:.3f})"


@pytest.mark.parametrize("name", sorted(NATIVE))
def test_native_recovers_x_dependent_coupling(name):
    # correlation flips sign with x0: a constant copula cannot represent this,
    # a native joint sampler conditioned on x should.
    dgp = _dgp(lambda X: RHO * np.sign(X[:, 0]) * (np.abs(X[:, 0]) > 0.3)
               + 0.0 * (np.abs(X[:, 0]) <= 0.3))
    Xtr, Ytr, Xte, rho = dgp
    keep = np.abs(Xte[:, 0]) > 0.4          # away from the switch
    dgp = (Xtr, Ytr, Xte[keep], rho[keep])
    err = _corr_error(NATIVE[name](), dgp)
    assert err < 0.35, f"{name}: mean |corr - rho| = {err:.3f}"


def test_sls_region_coverage(const_dgp):
    # the learned tau-region itself should cover ~tau of fresh data
    Xtr, Ytr, _, _ = const_dgp
    Xte, Yte, _, _ = _dgp(lambda X: np.full(len(X), RHO), n=600, seed=1)
    m = _sls().fit(Xtr, Ytr)
    cov = m.region_contains(Xte, Yte).mean()
    assert 0.8 < cov < 0.97, cov


def test_sls_flow_is_invertible(const_dgp):
    import torch

    Xtr, Ytr, _, _ = const_dgp
    m = _sls().fit(Xtr, Ytr)
    x = m._tx(Xtr[:100])
    y = torch.as_tensor((Ytr[:100] - m._y_mu) / m._y_sd, dtype=torch.float32)
    with torch.no_grad():
        back = m._net.from_latent(m._net.to_latent(y, x), x)
    assert float((back - y).abs().max()) < 1e-5


def test_sls_registered():
    from scoringbench.multivariate.models import MODELS

    assert "sls_tabicl" in MODELS
    assert not any(k.endswith("_sls_tabicl") for k in MODELS)
