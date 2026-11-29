"""Curated **real** multi-target regression datasets (source ``scoringbench``).

Sources 1 and 2 of the multivariate benchmark are both *constructions*: source 1
promotes features of a 1-D dataset into targets, source 2 draws copula-coupled
residuals so independence fails by design. Neither answers the question a
practitioner actually has -- *on real data that was collected as multi-target,
does modelling the joint distribution beat a product of marginals?* This source
supplies that: datasets whose targets were measured jointly in the world, with
the target block declared by the data creators.

The datasets come from the ``multitarget_datasets`` repository, included as a git
submodule next to this module (:data:`DATASETS_DIR`)::

    git submodule update --init scoringbench/multivariate/multitarget_datasets

A dataset enters the suite when its ``description.json`` carries
``has_conditional_multitarget_dependence: true``. The dataset repository sets that
flag from its model-free KCI screen (``mtd-kci-screen``, d = 2: the targets stay
dependent given X), so no screening code lives in ScoringBench. Datasets whose
creators prescribe a fixed split (``split`` in ``description.json``) are left out
for now; datasets with group labels (``groups``) are cross-validated group-wise
(the loader returns the group labels, see :func:`load_native_scoringbench`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SOURCE_NAME = "scoringbench"

#: The ``multitarget_datasets`` git submodule.
DATASETS_DIR = Path(__file__).with_name("multitarget_datasets")

#: ``description.json`` flag set by the dataset repository's KCI screen.
DEPENDENCE_FLAG = "has_conditional_multitarget_dependence"

#: Remaining feature NaNs are median-imputed (then this value for all-NaN
#: medians), as before; the CV loop imputes again on each training fold.
_FEATURE_NAN_FILL = 0.0


def _data_dir(datasets_dir: str | Path | None = None) -> Path:
    data = Path(datasets_dir or DATASETS_DIR) / "data"
    if not data.is_dir():
        raise FileNotFoundError(
            f"multitarget_datasets not found at {data.parent}. Initialise the submodule with "
            "`git submodule update --init scoringbench/multivariate/multitarget_datasets` "
            "(needs git-lfs for the parquet files).")
    return data


def list_descriptions(datasets_dir: str | Path | None = None) -> list[tuple[str, Path, dict]]:
    """``(slug, folder, description)`` of every dataset in the submodule, sorted by slug."""
    out = []
    for f in sorted(_data_dir(datasets_dir).glob("*/dataset_*/description.json")):
        out.append((f.parent.name[len("dataset_"):], f.parent,
                    json.loads(f.read_text(encoding="utf-8"))))
    return sorted(out, key=lambda t: t[0])


def enumerate_native_scoringbench(target_dim: int, sample_size: int,
                                  datasets_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """Stable-ordered configs for every flagged dataset with at least ``target_dim`` targets.

    ``target_dim`` selects the leading ``target_dim`` targets (``target_0..``, the
    column order of ``Y.parquet``; the KCI flag is computed on the first two).
    Datasets with fewer targets are skipped rather than padded, and datasets with
    a creator-prescribed split are skipped (not supported yet).

    Ordering is by dataset slug so ``--dataset_index`` (SLURM arrays) maps
    deterministically.
    """
    d = int(target_dim)
    n = int(sample_size)
    configs: list[dict[str, Any]] = []
    for slug, folder, desc in list_descriptions(datasets_dir):
        if not desc.get(DEPENDENCE_FLAG) or desc.get("split"):
            continue
        targets = list(desc.get("target_cols") or [])
        if len(targets) < d:
            continue
        groups = desc.get("groups") or None
        configs.append({
            "name": f"{slug}_d{d}",
            "id": slug,
            "source": SOURCE_NAME,
            "dataset_slug": slug,
            "folder": str(folder),
            "target_cols": targets[:d],          # original names, for reference
            "all_target_cols": targets,
            "groups": ({"file": groups.get("file", "groups.parquet"), "column": groups["column"]}
                       if groups else None),
            "target_dim": d,
            "n_samples": n,
        })
    return configs


def _numeric_features(X: pd.DataFrame) -> pd.DataFrame:
    """Numeric copy of X (same coercion as the dataset repository's KCI screen)."""
    cols = {}
    for c in X.columns:
        s = X[c]
        if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            try:
                s = pd.to_numeric(s, errors="coerce")
            except (TypeError, ValueError):
                continue
        cols[str(c)] = s.astype(float)
    X = pd.DataFrame(cols, index=X.index)
    return X.loc[:, X.notna().any()]                   # drop all-NaN (non-coercible) columns


def load_native_scoringbench(ds_config: dict[str, Any], target_dim: int | None = None):
    """Load one dataset as ``(X, Y)``, or ``(X, Y, groups)`` when it has group labels.

    ``Y`` holds the first ``d`` targets, named ``target_0 .. target_{d-1}``; rows
    with a missing value in any used target are dropped. ``X`` is ``X.parquet``
    (which never contains a target) coerced to numeric; columns that coerce
    entirely to NaN are dropped and remaining NaNs are median-imputed. ``groups``
    is a row-aligned array of group ids: rows of one group must not be split
    between training and test.

    Raises ``ValueError`` -- which the runner treats as "skip this dataset" --
    when the data are missing or too few rows / no features remain.
    """
    d = int(target_dim) if target_dim is not None else int(ds_config["target_dim"])
    folder = Path(ds_config["folder"])
    if not (folder / "X.parquet").exists():
        raise ValueError(f"{ds_config['dataset_slug']}: no X.parquet in {folder} "
                         "(git-lfs files not pulled, or a recipe-only dataset)")
    X = pd.read_parquet(folder / "X.parquet")
    Y = pd.read_parquet(folder / "Y.parquet")
    if Y.shape[1] < d:
        raise ValueError(f"{ds_config['dataset_slug']}: only {Y.shape[1]} targets, d={d} requested")

    Y = Y.iloc[:, :d].apply(pd.to_numeric, errors="coerce").astype(float)
    keep = Y.notna().all(axis=1).to_numpy()
    if int(keep.sum()) < 10:
        raise ValueError(f"{ds_config['dataset_slug']}: only {int(keep.sum())} rows have all "
                         f"{d} targets")

    X = _numeric_features(X)
    if X.shape[1] == 0:
        raise ValueError(f"{ds_config['dataset_slug']}: no usable numeric feature columns")
    X, Y = X.loc[keep], Y.loc[keep]
    X = X.fillna(X.median(numeric_only=True)).fillna(_FEATURE_NAN_FILL)
    Y.columns = [f"target_{i}" for i in range(d)]
    X, Y = X.reset_index(drop=True), Y.reset_index(drop=True)

    spec = ds_config.get("groups")
    if not spec:
        return X, Y
    groups = pd.read_parquet(folder / spec["file"])[spec["column"]].to_numpy()
    if len(groups) != len(keep):
        raise ValueError(f"{ds_config['dataset_slug']}: {spec['file']} is not row-aligned with X/Y")
    return X, Y, np.asarray(groups)[keep]
