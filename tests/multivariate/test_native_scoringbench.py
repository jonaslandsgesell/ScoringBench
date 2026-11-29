"""The ``scoringbench`` source (multitarget_datasets submodule) and the group-wise CV split."""

import numpy as np
import pandas as pd
import pytest

from scoringbench.multivariate import native_scoringbench as nsb
from scoringbench.multivariate.runner import cv_fold_indices
from scoringbench.multivariate.sources import get_source

try:
    _DESCRIPTIONS = nsb.list_descriptions()
except FileNotFoundError:  # submodule not initialised
    _DESCRIPTIONS = None
needs_data = pytest.mark.skipif(_DESCRIPTIONS is None, reason="multitarget_datasets submodule not initialised")


@needs_data
@pytest.mark.parametrize("dim", [2, 3, 5, 10])
def test_enumeration_uses_only_flagged_datasets_without_fixed_split(dim):
    configs = get_source("scoringbench").enumerate_datasets(dim, 3000)
    by_slug = {slug: desc for slug, _, desc in _DESCRIPTIONS}
    expected = sorted(slug for slug, desc in by_slug.items()
                      if desc.get(nsb.DEPENDENCE_FLAG) and not desc.get("split") and desc["d_y"] >= dim)
    assert [c["dataset_slug"] for c in configs] == expected  # sorted: stable --dataset_index
    assert expected, "no flagged datasets"
    for c in configs:
        assert c["name"] == f"{c['dataset_slug']}_d{dim}" and len(c["target_cols"]) == dim


@needs_data
def test_load_contract():
    config = get_source("scoringbench").enumerate_datasets(2, 3000)[0]
    X, Y, *rest = nsb.load_native_scoringbench(config, target_dim=2)
    assert list(Y.columns) == ["target_0", "target_1"] and len(X) == len(Y)
    assert not X.isna().any().any() and not Y.isna().any().any()
    assert all(pd.api.types.is_float_dtype(t) for t in X.dtypes)


@needs_data
def test_grouped_dataset_returns_aligned_groups():
    configs = [c for c in get_source("scoringbench").enumerate_datasets(2, 3000) if c["groups"]]
    assert configs, "expected at least one flagged dataset with group labels"
    for config in configs:
        X, Y, groups = nsb.load_native_scoringbench(config, target_dim=2)
        assert len(groups) == len(X) == len(Y)
        assert len(np.unique(groups)) >= 5


def test_group_folds_are_disjoint_and_cover_every_row():
    rng = np.random.default_rng(0)
    groups = rng.integers(0, 40, size=500)
    folds = cv_fold_indices(500, n_folds=5, repeat_seed=1, sample_size=0, groups=groups)
    tested = np.concatenate([test for _, test in folds])
    assert np.array_equal(np.sort(tested), np.arange(500))      # each row tested exactly once
    for train, test in folds:
        assert not set(groups[train]) & set(groups[test])     # no group on both sides


def test_group_folds_survive_subsampling_and_change_with_seed():
    groups = np.repeat(np.arange(60), 50)                       # 3000 rows
    a = cv_fold_indices(3000, n_folds=5, repeat_seed=1, sample_size=1000, groups=groups)
    b = cv_fold_indices(3000, n_folds=5, repeat_seed=2, sample_size=1000, groups=groups)
    for train, test in a:
        assert len(train) == 800 and len(test) == 200
        assert not set(groups[train]) & set(groups[test])
    assert any(set(groups[ta]) != set(groups[tb]) for (_, ta), (_, tb) in zip(a, b))


def test_without_groups_split_is_unchanged_kfold():
    from sklearn.model_selection import KFold
    folds = cv_fold_indices(100, n_folds=5, repeat_seed=3, sample_size=0)
    ref = list(KFold(5, shuffle=True, random_state=3).split(np.arange(100)))
    for (tr, te), (rtr, rte) in zip(folds, ref):
        assert np.array_equal(tr, rtr) and np.array_equal(te, rte)
