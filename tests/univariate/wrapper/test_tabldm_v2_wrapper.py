"""TabLDM v2 wrapper contracts without checkpoints or GPU inference."""

import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scoringbench.univariate.wrappers import tabldm_v2
from scoringbench.univariate.wrappers.tabldm_v2 import (
    QUANTILE_LEVELS,
    TabLDMv2Wrapper,
    categorical_positions,
    resolve_tabldm_v2_checkpoint,
)


class _Regressor:
    """Minimal stand-in for ``tabldm.TabLDMv2Regressor``."""

    def __init__(self, model_path=None, device=None, **kwargs):
        self.model_path = model_path
        self.device = device
        self.kwargs = kwargs
        self.params = {}
        self.fitted = False
        self.cat_indices_on_fit = None

    def set_params(self, **kwargs):
        self.params.update(kwargs)

    def fit(self, X, y):
        self.fitted = True
        self.cat_indices_on_fit = self.params.get("cat_indices")
        return self

    def _predict_table(self, X):
        n = len(X)
        return np.tile(QUANTILE_LEVELS, (n, 1))

    def predict(self, X, output_type="mean"):
        q = self._predict_table(X)
        if output_type == "mean":
            return q.mean(axis=1)
        return np.median(q, axis=1)


@pytest.fixture
def regressor(monkeypatch, tmp_path):
    ckpt = tmp_path / "reg_v2.ckpt"
    ckpt.write_bytes(b"stub")
    monkeypatch.setenv("TABLDM_V2_CKPT", str(ckpt))
    monkeypatch.setitem(sys.modules, "tabldm", SimpleNamespace(TabLDMv2Regressor=_Regressor))
    return _Regressor


def _frame(n=6, with_category=True):
    rng = np.random.default_rng(0)
    data = {"num": rng.normal(size=n)}
    if with_category:
        data["cat"] = pd.Categorical(rng.choice(list("abc"), n), categories=list("abc"))
    return pd.DataFrame(data)


def test_supports_categorical_declared():
    assert TabLDMv2Wrapper.supports_categorical is True


def test_forwards_constructor_arguments(regressor):
    model = TabLDMv2Wrapper(device="cuda:0", cat_indices=[0])
    assert model._model.device == "cuda:0"
    assert model._cat_indices == [0]


def test_fit_derives_cat_indices_from_category_dtype(regressor):
    X = _frame()
    model = TabLDMv2Wrapper(device="cuda:0").fit(X, np.arange(len(X), dtype=float))
    assert model._model.fitted
    assert model._model.cat_indices_on_fit == [1]


def test_fit_without_categoricals_passes_none(regressor):
    X = _frame(with_category=False)
    model = TabLDMv2Wrapper(device="cuda:0").fit(X, np.arange(len(X), dtype=float))
    assert model._model.cat_indices_on_fit is None


def test_explicit_cat_indices_used_verbatim(regressor):
    X = _frame()
    model = TabLDMv2Wrapper(device="cuda:0", cat_indices=[0]).fit(
        X, np.arange(len(X), dtype=float)
    )
    assert model._model.cat_indices_on_fit == [0]


def test_empty_explicit_list_is_none(regressor):
    model = TabLDMv2Wrapper(device="cuda:0", cat_indices=[]).fit(
        _frame(), np.arange(6, dtype=float)
    )
    assert model._model.cat_indices_on_fit is None


def test_categorical_positions_counts_bool_as_categorical():
    X = pd.DataFrame({"a": [1.0, 2.0], "b": [True, False], "c": pd.Categorical(["x", "y"])})
    assert categorical_positions(X) == [1, 2]


def test_predict_distribution_uses_quantile_table(regressor):
    model = TabLDMv2Wrapper(device="cuda:0").fit(_frame(), np.arange(6, dtype=float))
    dist = model.predict_distribution(_frame(n=4))
    assert dist.probas.shape[0] == 4
    np.testing.assert_allclose(dist.probas.sum(axis=1), 1.0)
    np.testing.assert_allclose(model.predict(_frame(n=4)), QUANTILE_LEVELS.mean(), atol=1e-12)


def test_wrong_quantile_shape_rejected(regressor, monkeypatch):
    class Flat(_Regressor):
        def _predict_table(self, X):
            return np.zeros(len(X))

    monkeypatch.setitem(sys.modules, "tabldm", SimpleNamespace(TabLDMv2Regressor=Flat))
    model = TabLDMv2Wrapper(device="cuda:0").fit(_frame(), np.arange(6, dtype=float))
    with pytest.raises(ValueError, match="must return"):
        model.predict_distribution(_frame(n=2))


def test_non_finite_quantiles_rejected(regressor, monkeypatch):
    class NaN(_Regressor):
        def _predict_table(self, X):
            q = super()._predict_table(X)
            q[0, 0] = np.nan
            return q

    monkeypatch.setitem(sys.modules, "tabldm", SimpleNamespace(TabLDMv2Regressor=NaN))
    model = TabLDMv2Wrapper(device="cuda:0").fit(_frame(), np.arange(6, dtype=float))
    with pytest.raises(ValueError, match="non-finite"):
        model.predict_distribution(_frame(n=2))


def test_missing_checkpoint_raises(regressor, monkeypatch, tmp_path):
    monkeypatch.delenv("TABLDM_V2_CKPT", raising=False)
    monkeypatch.setattr(tabldm_v2, "HF_REPO_ID", None)
    with pytest.raises(FileNotFoundError, match="TABLDM_V2_CKPT"):
        TabLDMv2Wrapper(device="cuda:0")


def test_checkpoint_resolver_reads_env(tmp_path, monkeypatch):
    ckpt = tmp_path / "reg_v2.ckpt"
    ckpt.write_bytes(b"stub")
    monkeypatch.setenv("TABLDM_V2_CKPT", str(ckpt))
    assert resolve_tabldm_v2_checkpoint() == str(ckpt)


def test_checkpoint_resolver_raises_without_locations(monkeypatch, tmp_path):
    monkeypatch.delenv("TABLDM_V2_CKPT", raising=False)
    monkeypatch.setattr(tabldm_v2, "HF_REPO_ID", None)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match="TABLDM_V2_CKPT"):
        resolve_tabldm_v2_checkpoint()
