"""Shared finite-level spacings for forecast and dataset diagnostics."""

import numpy as np

LEVELS = (0.99, 0.995, 0.9975)


def pickands(q):
    """Compute one index per column of three ordered quantiles."""
    a, b = np.diff(q, axis=0)
    if np.any(a <= 0) or np.any(b <= 0):
        raise ValueError("Nonpositive quantile spacing")
    return np.log2(b / a)


def mean_index(q):
    """Compute ξ̂ in Equation (2) after sorting the three quantiles within each row."""
    return float(np.mean(pickands(np.sort(q, axis=0))))
