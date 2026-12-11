"""Shared utilities for sample-based ScoringBench wrappers.

``SampleBasedWrapper``
    Base class for genuinely sample-based models (normalizing flows, BART, …).
    Subclasses only implement ``_draw_samples(X, n)`` returning an
    ``(n_test, n)`` array of conditional draws of the target.  The base class
    accumulates draws in chunks, tops them up until the Brooks & Gelman PSRF
    converges (``scoringbench.common.convergence``), and converts the pooled
    draws into a ``DistributionPrediction``.
"""

from __future__ import annotations

import numpy as np

from ...common.convergence import top_up
from .base import DistributionPrediction, ProbabilisticWrapper


# ---------------------------------------------------------------------------
# Samples -> DistributionPrediction
# ---------------------------------------------------------------------------

def samples_to_distribution(
    samples: np.ndarray,
    n_bins: int | None = None,
    y_range: tuple[float, float] | None = None,
    *,
    train_range: tuple[float, float],
) -> DistributionPrediction:
    """Sanitize conditional draws and build a ``DistributionPrediction``.

    Thin adapter over :meth:`DistributionPrediction.from_samples`: it only
    replaces non-finite draws with a well-defined fallback, then hands the clean
    draws to the constructor, which reads them as Hazen quantiles.

    Parameters
    ----------
    samples : (n_test, n_draws) array
        Conditional samples of the target, one row per test instance.
    n_bins : int, optional
        Cap on native equal-mass nodes; ``None`` (default) keeps every draw.
    y_range : tuple[float, float], optional
        Fallback range for sanitizing non-finite samples.
    train_range : (y_lo, y_hi), required
        Shared train-target range the density rules regrid onto.
    """
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim == 1:
        samples = samples[:, None]

    # Replace any non-finite draws with the per-row median; if a whole row is
    # non-finite fall back to the y_range midpoint (or 0 when y_range is None).
    if not np.all(np.isfinite(samples)):
        finite = np.isfinite(samples)
        fallback = 0.0 if y_range is None else 0.5 * (float(y_range[0]) + float(y_range[1]))
        row_median = np.array([
            np.median(samples[i, finite[i]]) if finite[i].any() else fallback
            for i in range(samples.shape[0])
        ])
        samples = np.where(finite, samples, row_median[:, None])

    return DistributionPrediction.from_samples(
        samples, n_bins=n_bins, train_range=train_range
    )


# ---------------------------------------------------------------------------
# Sample-based wrapper base
# ---------------------------------------------------------------------------

class SampleBasedWrapper(ProbabilisticWrapper):
    """Base class for models whose predictive density is accessed via sampling.

    Subclasses implement :meth:`_draw_samples`, which must return fresh draws on
    every call. The PMF is derived from the pooled draws.

    Class attributes
    ----------------
    N_SAMPLES : int
        Initial draws per test instance (default 300).
    SAMPLE_CHUNK : int
        Draws requested per call to ``_draw_samples``; 0 draws each request in one call.
    N_BINS : int or None
        Cap on native equal-mass nodes passed to
        :func:`samples_to_distribution`; ``None`` keeps every draw.
    """

    N_SAMPLES: int = 300
    SAMPLE_CHUNK: int = 100
    N_BINS: int | None = None

    def _draw_samples(self, X, n_samples: int) -> np.ndarray:
        """Return an ``(n_test, n_samples)`` array of conditional target draws."""
        raise NotImplementedError

    def _draw_chunked(self, X, n: int) -> np.ndarray:
        chunk = int(self.SAMPLE_CHUNK) or n
        collected: list[np.ndarray] = []
        n_have = 0
        while n_have < n:
            s = np.asarray(self._draw_samples(X, min(chunk, n - n_have)), dtype=np.float64)
            if s.ndim == 1:
                s = s[:, None]
            collected.append(s)
            n_have += s.shape[1]
        return np.concatenate(collected, axis=1)

    def _collect_samples(self, X) -> np.ndarray:
        """``N_SAMPLES`` draws, topped up until the Brooks & Gelman PSRF converges (:func:`top_up`)."""
        return top_up(self._draw_chunked(X, int(self.N_SAMPLES)), lambda n: self._draw_chunked(X, n), type(self).__name__)

    def predict_distribution(self, X) -> DistributionPrediction:
        samples = self._collect_samples(X)
        return samples_to_distribution(
            samples, n_bins=self.N_BINS, train_range=self._y_train_range
        )

    def predict(self, X) -> np.ndarray:
        return self._collect_samples(X).mean(axis=1)
