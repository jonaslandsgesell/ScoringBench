"""Both multivariate wrapper bases top up with fresh draws while ``sqrt(MPSRF)`` is above ``EPSILON``."""

from __future__ import annotations

import numpy as np
import pytest

from scoringbench.common import convergence
from scoringbench.multivariate import config as _cfg
from scoringbench.multivariate.wrappers import IndependentMultiOutputWrapper
from scoringbench.multivariate.wrappers.sample_based import SampleBasedWrapper

from .test_coupling_recovery import _GaussGridSampler

N_TEST = 5
N_START = 16


class _Toy(SampleBasedWrapper):
    N_SAMPLES = N_START
    SAMPLE_CHUNK = 30

    def __init__(self, d: int = 2):
        self._d = d
        self._rng = np.random.default_rng(0)

    def fit(self, X, Y):
        return self

    def _draw_samples(self, X, n_samples):
        return self._rng.standard_normal((len(X), n_samples, self._d))


def _independent(d: int = 2) -> IndependentMultiOutputWrapper:
    rng = np.random.default_rng(0)
    X = rng.standard_normal((200, 2))
    Y = X[:, :1] + rng.standard_normal((200, d))
    return IndependentMultiOutputWrapper(_GaussGridSampler, n_draws=N_START, seed=0).fit(X, Y)


@pytest.mark.parametrize("make", [_Toy, _independent])
def test_tops_up_until_converged(monkeypatch, make):
    monkeypatch.setattr(_cfg, "CONV_ENABLED", True)
    samples = make().predict_ensemble(np.zeros((N_TEST, 2))).samples
    assert samples.shape[1] > N_START
    assert (samples.shape[1] - N_START) % convergence.BATCH_SIZE == 0
    assert np.unique(samples[0, :, 0]).size == samples.shape[1]
    # Re-checked with a fresh random partition, so allow slack above EPSILON.
    assert np.sqrt(convergence.max_mpsrf(samples, np.random.default_rng(1))) < 1.02 * convergence.EPSILON


@pytest.mark.parametrize("make", [_Toy, _independent])
def test_disabled_emits_n_draws(monkeypatch, make):
    monkeypatch.setattr(_cfg, "CONV_ENABLED", False)
    assert make().predict_ensemble(np.zeros((N_TEST, 2))).samples.shape == (N_TEST, N_START, 2)
