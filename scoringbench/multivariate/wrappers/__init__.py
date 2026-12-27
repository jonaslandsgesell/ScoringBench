"""Multivariate ScoringBench model wrappers.

Layout mirrors ``scoringbench.univariate.wrappers`` but the wrappers are built
*directly* on the base libraries (``tabpfn``, ``tabicl``) — nothing here imports
from ``scoringbench.univariate``.

* :class:`BaseSampler` — abstract per-dimension conditional sampler with shared
  monotone-PCHIP ``cdf`` / ``quantile`` / ``sample``.
* :class:`TabPFNSampler`, :class:`TabICLSampler`, :class:`CausiloSampler` —
  concrete samplers, each implementing the model-specific CDF grid.
* :class:`IndependentMultiOutputWrapper`, :class:`CopulaMultiOutputWrapper`,
  :class:`ChainedMultiOutputWrapper` — the three composition modes, all sharing
  ``_ComposedMultiOutputWrapper``.
"""

from __future__ import annotations

from .base import MultivariateWrapper, as_2d_features, as_2d_targets
from .base_sampler import BaseSampler, CDFNodes, crps_piecewise_linear
from .baselines import (
    ChainedMultiOutputWrapper,
    CopulaMultiOutputWrapper,
    IndependentMultiOutputWrapper,
)
from .causilo_sampler import CausiloSampler
from .drforest_sampler import DRForestMultiOutputWrapper
from .engression_sampler import EngressionMultiOutputWrapper
from .dspp_sampler import DSPPMultiOutputWrapper
from .forest_diffusion_sampler import ForestDiffusionMultiOutputWrapper
from .ngboost_mvn_sampler import NGBoostMVNMultiOutputWrapper
from .sample_based import SampleBasedWrapper
from .sls_sampler import SLSMultiOutputWrapper
from .tabicl_sampler import TabICLSampler
from .tabpfn_sampler import TabPFNSampler
from .vine_sampler import VineMultiOutputWrapper

__all__ = [
    "MultivariateWrapper",
    "SampleBasedWrapper",
    "BaseSampler",
    "CDFNodes",
    "crps_piecewise_linear",
    "CausiloSampler",
    "TabPFNSampler",
    "TabICLSampler",
    "IndependentMultiOutputWrapper",
    "CopulaMultiOutputWrapper",
    "ChainedMultiOutputWrapper",
    "ForestDiffusionMultiOutputWrapper",
    "DRForestMultiOutputWrapper",
    "EngressionMultiOutputWrapper",
    "SLSMultiOutputWrapper",
    "NGBoostMVNMultiOutputWrapper",
    "DSPPMultiOutputWrapper",
    "VineMultiOutputWrapper",
    "as_2d_features",
    "as_2d_targets",
]
