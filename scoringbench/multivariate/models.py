"""Model registry for the multivariate benchmark.

Each entry is a zero-arg factory returning a fresh, unfitted
:class:`MultivariateWrapper`. We cross two *composition strategies* with two
*base samplers*:

Strategies
----------
* **independent** — :class:`IndependentMultiOutputWrapper` (baseline **A**):
  each target dimension is predicted independently; the joint has no learned
  cross-dimensional dependence.
* **copula** — :class:`CopulaMultiOutputWrapper`: the same conditional marginals
  as *independent*, glued with a vine copula fit on their PIT pseudo-
  observations; captures residual cross-dimensional dependence.
* **chained** — :class:`ChainedMultiOutputWrapper` (baseline **B**): a sampling
  analogue of the product rule ``Π_k p(y_k | x, y_{<k})``; captures
  cross-dimensional dependence.

Direct multivariate models
---------------------------
* **forest_diffusion** — :class:`ForestDiffusionMultiOutputWrapper`: a *native*
  multivariate sampler (Forest-Diffusion / Forest-Flow) that diffuses the whole
  ``d``-dimensional target block jointly, conditioned on the features.  It is
  **not** crossed with the composition strategies — there is a single
  ``forest_diffusion`` entry, no independent / copula / chained variants.
* **drforest** — :class:`DRForestMultiOutputWrapper`: a *native* multivariate
  sampler (Distributional Random Forest, ``drforest`` package) that grows an
  MMD-split forest on the joint target block and draws via the per-row leaf
  weights (weighted bootstrap of the training targets).  Also a single
  ``drforest`` entry, no composition variants.
* **engression_v1_1** — :class:`EngressionMultiOutputWrapper`: a *native* multivariate
  sampler (``engression`` 1.1), one noise-driven network that outputs the joint target
  vector and is trained with the energy score.
* **sls_tabicl** — :class:`SLSMultiOutputWrapper`: a *native* multivariate
  sampler induced by Super-Level-Set regression (Braun, Jordan & Bach 2026):
  a volume-minimising flow-based Mahalanobis frontier, sampled uniformly on its
  level-set shells with the shell law learned by TabICL.
* **ngboost_mvn_v0_7** — :class:`NGBoostMVNMultiOutputWrapper`: a *native*
  multivariate sampler (NGBoost 0.7 with a multivariate-normal output) that
  boosts the mean and the Cholesky factor of the precision matrix jointly.
* **dspp_gpytorch_v1** — :class:`DSPPMultiOutputWrapper`: a *native* multivariate
  sampler (multitask Deep Sigma Point Process, ``gpytorch``): a two-layer
  variational GP whose predictive law is a Gaussian mixture over quadrature
  sites shared by all targets.
* **vine_pyvinecopulib_v1_0** — :class:`VineMultiOutputWrapper`: a *native*
  multivariate sampler that fits one nonparametric vine copula on ``[Y, X]`` and
  draws training targets with weights ``c(u_y, u_x) / c(u_y)``.  Unlike
  *copula*, it uses no conditional marginal models.

Base samplers
-------------
* **tabpfn_v3** — :class:`TabPFNSampler` on the TabPFN v3 checkpoint.
* **tabpfn_realv2_5** — :class:`TabPFNSampler` on the TabPFN v2.5 (``real``)
  checkpoint.
* **tabicl** — :class:`TabICLSampler`.

Everything is built directly on the ``tabpfn`` / ``tabicl`` libraries; nothing
here imports ``scoringbench.univariate``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from . import config as cfg
from .wrappers import (
    ChainedMultiOutputWrapper,
    CopulaMultiOutputWrapper,
    DRForestMultiOutputWrapper,
    EngressionMultiOutputWrapper,
    DSPPMultiOutputWrapper,
    ForestDiffusionMultiOutputWrapper,
    IndependentMultiOutputWrapper,
    NGBoostMVNMultiOutputWrapper,
    SLSMultiOutputWrapper,
    TabICLSampler,
    TabPFNSampler,
    VineMultiOutputWrapper,
)

# ---------------------------------------------------------------------------
# TabPFN checkpoint paths (mirrors the univariate front script)
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH_MAP = {
    "realv2_5": str(_PROJECT_ROOT / "tabpfn-v2.5-regressor-v2.5_real.ckpt"),
    "v2_6": str(_PROJECT_ROOT / "tabpfn-v2.6-regressor-v2.6_default.ckpt"),
    "v3": str(_PROJECT_ROOT / "tabpfn-v3-regressor-v3_default.ckpt"),
}


# ---------------------------------------------------------------------------
# Per-dimension base sampler factories
# ---------------------------------------------------------------------------

def _tabpfn_v3_sampler() -> TabPFNSampler:
    return TabPFNSampler(
        model_path=MODEL_PATH_MAP["v3"],
        ignore_pretraining_limits=True,
    )


def _tabpfn_realv2_5_sampler() -> TabPFNSampler:
    return TabPFNSampler(
        model_path=MODEL_PATH_MAP["realv2_5"],
        ignore_pretraining_limits=True,
    )


def _tabicl_sampler() -> TabICLSampler:
    return TabICLSampler()


# Named per-dim samplers we cross with the composition strategies.
BASE_SAMPLERS: dict[str, Callable[[], object]] = {
    "tabpfn_v3": _tabpfn_v3_sampler,
    "tabpfn_realv2_5": _tabpfn_realv2_5_sampler,
    "tabicl": _tabicl_sampler,
}


# ---------------------------------------------------------------------------
# Model registry — {name: zero-arg factory -> MultivariateWrapper}
# ---------------------------------------------------------------------------

def _make_independent(sampler_factory: Callable[[], object]):
    return lambda: IndependentMultiOutputWrapper(
        sampler_factory=sampler_factory,
        n_draws=int(cfg.N_DRAWS),
        seed=int(cfg.SEED),
    )


def _make_copula(sampler_factory: Callable[[], object]):
    return lambda: CopulaMultiOutputWrapper(
        sampler_factory=sampler_factory,
        n_draws=int(cfg.N_DRAWS),
        seed=int(cfg.SEED),
        pit_jitter=float(getattr(cfg, "COPULA_PIT_JITTER", 1e-4)),
        n_pit_folds=int(getattr(cfg, "COPULA_PIT_FOLDS", 5)),
    )


def _make_chained(sampler_factory: Callable[[], object]):
    return lambda: ChainedMultiOutputWrapper(
        sampler_factory=sampler_factory,
        n_draws=int(cfg.N_DRAWS),
        seed=int(cfg.SEED),
        n_orders=int(getattr(cfg, "CHAINED_N_ORDERS", 3)),
    )


def _forest_diffusion() -> ForestDiffusionMultiOutputWrapper:
    # Native multivariate sampler: the whole d-dim target block is diffused
    # jointly (no per-dimension composition), so there is exactly one direct
    # model — no independent / copula / chained variants.
    return ForestDiffusionMultiOutputWrapper(
        n_draws=int(cfg.N_DRAWS),
        random_state=int(cfg.SEED),
    )


def _drforest() -> DRForestMultiOutputWrapper:
    # Native multivariate sampler: an MMD-split distributional random forest is
    # grown on the joint d-dim target block and sampled via per-row leaf weights
    # (weighted bootstrap). Like forest_diffusion, a single direct model — no
    # independent / copula / chained variants.
    return DRForestMultiOutputWrapper(
        n_draws=int(cfg.N_DRAWS),
        random_state=int(cfg.SEED),
    )


def _engression_v1_1() -> EngressionMultiOutputWrapper:
    return EngressionMultiOutputWrapper(
        n_draws=int(cfg.N_DRAWS),
        random_state=int(cfg.SEED),
    )


def _sls_tabicl() -> SLSMultiOutputWrapper:
    # Native multivariate sampler induced by Super-Level-Set regression
    # (flow-based Mahalanobis frontier, tau = 0.9): uniform on each level-set
    # shell, with the shell law (score log G | x) learned by TabICL on a
    # held-out split. Single direct entry, no composition variants.
    return SLSMultiOutputWrapper(
        tau=0.9,
        score_sampler_factory=_tabicl_sampler,
        n_draws=int(cfg.N_DRAWS),
        random_state=int(cfg.SEED),
    )


def _ngboost_mvn() -> NGBoostMVNMultiOutputWrapper:
    return NGBoostMVNMultiOutputWrapper(
        n_draws=int(cfg.N_DRAWS),
        random_state=int(cfg.SEED),
    )


def _dspp_gpytorch_v1() -> DSPPMultiOutputWrapper:
    return DSPPMultiOutputWrapper(
        n_draws=int(cfg.N_DRAWS),
        random_state=int(cfg.SEED),
    )


def _vine() -> VineMultiOutputWrapper:
    return VineMultiOutputWrapper(
        n_draws=int(cfg.N_DRAWS),
        random_state=int(cfg.SEED),
    )


#: Comment out entries you do not want to run locally.
MODELS: dict[str, Callable[[], object]] = {}
for _base_name, _base_factory in BASE_SAMPLERS.items():
    MODELS[f"independent_{_base_name}"] = _make_independent(_base_factory)
    MODELS[f"copula_{_base_name}"] = _make_copula(_base_factory)
    MODELS[f"chained_{_base_name}"] = _make_chained(_base_factory)

# Direct multivariate samplers (no composition strategy applied).
MODELS["forest_diffusion"] = _forest_diffusion
MODELS["drforest"] = _drforest
MODELS["engression_v1_1"] = _engression_v1_1
MODELS["sls_tabicl"] = _sls_tabicl
MODELS["ngboost_mvn_v0_7"] = _ngboost_mvn
MODELS["dspp_gpytorch_v1"] = _dspp_gpytorch_v1
MODELS["vine_pyvinecopulib_v1_0"] = _vine
