import sys
from unittest.mock import Mock

import numpy as np
import pytest

from scoringbench.univariate.wrappers.tabpfn_client import TabPFNClientWrapper


@pytest.fixture
def regressor(monkeypatch):
    client = Mock()
    monkeypatch.setitem(sys.modules, "tabpfn_client", client)
    return client.TabPFNRegressor


def test_v4_selects_preset_per_training_fold(regressor):
    wrapper = TabPFNClientWrapper(access_token="test")
    X = np.ones((1000, 1))
    y = np.ones(1000)
    y[:10] = 0
    wrapper.fit(X, y)
    assert regressor.call_args.kwargs["presets"] == "zero_inflated"

    y[10] = -1
    wrapper.fit(X, y)
    assert "presets" not in regressor.call_args.kwargs

    y[9:11] = 1
    wrapper.fit(X, y)
    assert "presets" not in regressor.call_args.kwargs


@pytest.mark.parametrize("kwargs", [{"presets": None}, {"presets": "grouped"}, {"model_path": "v3_default"}])
def test_preserves_explicit_presets_and_other_models(regressor, kwargs):
    wrapper = TabPFNClientWrapper(access_token="test", **kwargs)
    wrapper.fit(np.ones((3, 1)), [0, 0, 1])
    assert regressor.call_args.kwargs.get("presets") == kwargs.get("presets")
