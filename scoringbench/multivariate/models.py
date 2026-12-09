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
* **sls_tabicl** — :class:`SLSMultiOutputWrapper`: a *native* multivariate
  sampler induced by Super-Level-Set regression (Braun, Jordan & Bach 2026):
  a volume-minimising flow-based Mahalanobis frontier, sampled uniformly on its
  level-set shells with the shell law learned by TabICL.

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
    ForestDiffusionMultiOutputWrapper,
    IndependentMultiOutputWrapper,
    SLSMultiOutputWrapper,
    TabICLSampler,
    TabPFNSampler,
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
        # cCRPS along the same seeded orders as the chained wrapper.
        n_orders=int(getattr(cfg, "CHAINED_N_ORDERS", 3)),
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


#: Comment out entries you do not want to run locally.
MODELS: dict[str, Callable[[], object]] = {}
for _base_name, _base_factory in BASE_SAMPLERS.items():
    MODELS[f"independent_{_base_name}"] = _make_independent(_base_factory)
    MODELS[f"copula_{_base_name}"] = _make_copula(_base_factory)
    MODELS[f"chained_{_base_name}"] = _make_chained(_base_factory)

# Direct multivariate samplers (no composition strategy applied).
MODELS["forest_diffusion"] = _forest_diffusion
MODELS["drforest"] = _drforest
MODELS["sls_tabicl"] = _sls_tabicl
