"""Tests for the scaled CRPS (SCRPS) and the conditional scaled CRPS of the wrappers."""

from __future__ import annotations

import math

import numpy as np
import torch

from scoringbench.multivariate.wrappers import IndependentMultiOutputWrapper
from scoringbench.multivariate.wrappers.base_sampler import (
    mean_abs_difference_piecewise_linear,
    scrps_piecewise_linear,
)
from scoringbench.multivariate.wrappers.baselines import ChainedMultiOutputWrapper

from .test_conditional_crps import _GaussGridSampler, _dgp


def test_scrps_closed_form_uniform():
    # Uniform(0,1): E|X-X'| = 1/3, E|X-0.5| = 1/4.
    edges = torch.tensor([[0.0, 1.0]], dtype=torch.float64)
    cdf = torch.tensor([[0.0, 1.0]], dtype=torch.float64)
    assert abs(float(mean_abs_difference_piecewise_linear(edges, cdf)) - 1.0 / 3.0) < 1e-12
    got = float(scrps_piecewise_linear(edges, cdf, torch.tensor([0.5], dtype=torch.float64)))
    assert abs(got - (0.75 + 0.5 * math.log(1.0 / 3.0))) < 1e-12


def test_scrps_matches_gaussian_closed_form():
    # A fine piecewise-linear grid of N(0,1) must match the analytic Gaussian SCRPS.
    z = np.linspace(-8, 8, 20001)
    cdf_np = np.array([0.5 * (1 + math.erf(v / math.sqrt(2))) for v in z])
    cdf_np[0], cdf_np[-1] = 0.0, 1.0
    edges = torch.tensor(z[None, :], dtype=torch.float64)
    cdf = torch.tensor(cdf_np[None, :], dtype=torch.float64)
    for y in (0.0, 1.3, -2.5):
        phi = math.exp(-y * y / 2) / math.sqrt(2 * math.pi)
        big_phi = 0.5 * (1 + math.erf(y / math.sqrt(2)))
        mean_abs_error = y * (2 * big_phi - 1) + 2 * phi
        mean_abs_diff = 2 / math.sqrt(math.pi)
        expected = mean_abs_error / mean_abs_diff + 0.5 * math.log(mean_abs_diff)
        got = float(scrps_piecewise_linear(edges, cdf, torch.tensor([y], dtype=torch.float64)))
        assert abs(got - expected) < 1e-6


def test_scrps_rescaling_shifts_by_half_log_c():
    rng = np.random.default_rng(0)
    edges = torch.tensor(np.sort(rng.normal(size=(5, 30)), axis=1), dtype=torch.float64)
    cdf = torch.tensor(np.sort(rng.random((5, 30)), axis=1), dtype=torch.float64)
    cdf[:, 0], cdf[:, -1] = 0.0, 1.0
    y = torch.tensor(rng.normal(size=5), dtype=torch.float64)
    c = 250.0
    base = scrps_piecewise_linear(edges, cdf, y)
    scaled = scrps_piecewise_linear(c * edges, cdf, c * y)
    assert torch.allclose(scaled - base, torch.full_like(base, 0.5 * math.log(c)), atol=1e-10)


def _gaps(Xtr, Xte, Ytr, Yte):
    """Independent-minus-chained gap under the conditional CRPS and conditional SCRPS."""
    ind = IndependentMultiOutputWrapper(lambda: _GaussGridSampler(), n_draws=20).fit(Xtr, Ytr)
    ch = ChainedMultiOutputWrapper(lambda: _GaussGridSampler(), n_draws=20, n_orders=2).fit(Xtr, Ytr)
    return (ind.conditional_crps(Xte, Yte) - ch.conditional_crps(Xte, Yte),
            ind.conditional_scrps(Xte, Yte) - ch.conditional_scrps(Xte, Yte))


def test_conditional_scrps_gap_is_invariant_to_target_scale():
    Xtr, Xte, Ytr, Yte, _ = _dgp()
    crps_gap, scrps_gap = _gaps(Xtr, Xte, Ytr, Yte)
    scale = np.array([1.0, 1000.0])
    crps_gap_scaled, scrps_gap_scaled = _gaps(Xtr, Xte, Ytr * scale, Yte * scale)

    assert scrps_gap > 0, "chaining must beat independence on dependent targets"
    assert abs(scrps_gap_scaled - scrps_gap) < 1e-8 * max(1.0, abs(scrps_gap))
    # The conditional CRPS gap is not invariant: it is dominated by the rescaled target.
    assert crps_gap_scaled > 100 * crps_gap


def test_conditional_scrps_rewards_true_conditioning():
    Xtr, Xte, Ytr, Yte, rng = _dgp()
    ch = ChainedMultiOutputWrapper(lambda: _GaussGridSampler(), n_draws=20, n_orders=3).fit(Xtr, Ytr)
    Y_bad = Yte.copy()
    rng.shuffle(Y_bad[:, 0])
    assert ch.conditional_scrps(Xte, Yte) < ch.conditional_scrps(Xte, Y_bad)
