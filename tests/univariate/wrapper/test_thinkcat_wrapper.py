"""Unit tests for ThinkcatSmallWrapper (Thinkcat-Small, thinkcat==1.0.2)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scoringbench.univariate.wrappers.thinkcat import (
    HUB_REPO,
    HUB_REVISION,
    N_QUANTILES,
    QUANTILE_LEVELS,
    ThinkcatSmallWrapper,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_metadata_and_hub_commit_pinned():
    assert HUB_REPO == "Thinkcat-Labs/Thinkcat"
    assert re.fullmatch(r"[0-9a-f]{40}", HUB_REVISION)
    assert ThinkcatSmallWrapper.supports_categorical is True
    assert len(QUANTILE_LEVELS) == N_QUANTILES == 999
    assert np.isclose(QUANTILE_LEVELS[0], 0.001) and np.isclose(QUANTILE_LEVELS[-1], 0.999)

    entries = json.loads((REPO_ROOT / "scoringbench" / "univariate" / "models.json").read_text())
    names = {e["model_name"] for e in entries}
    assert "thinkcat_small" in names


def test_registered_in_models():
    from scoringbench.univariate.models import MODELS

    assert "thinkcat_small" in MODELS


def test_thinkcat_small_fit_predict_and_distribution():
    pytest.importorskip("thinkcat")
    rng = np.random.default_rng(0)
    n = 60
    X = pd.DataFrame(
        {
            "num": rng.normal(size=n),
            "cat": pd.Categorical(rng.choice(["a", "b", "c"], size=n), categories=["a", "b", "c"]),
        }
    )
    y = pd.Series(2.0 * X["num"] + (X["cat"] == "b").astype(float) * 3.0 + 0.1 * rng.normal(size=n))

    w = ThinkcatSmallWrapper(n_estimators=2, device="cpu").fit(X.iloc[:48], y.iloc[:48])
    pred = w.predict(X.iloc[48:])
    assert pred.shape == (12,) and np.isfinite(pred).all()

    dist = w.predict_distribution(X.iloc[48:])
    mean = np.asarray(dist.mean, dtype=float)
    assert mean.shape == (12,) and np.isfinite(mean).all()
