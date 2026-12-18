"""Xiaomi-TabLDM v2 wrapper for ScoringBench.

Wraps ``tabldm.TabLDMv2Regressor`` (a Kumo-style backbone with a sparse-MoE
feed-forward stack, inference-only). The regression head emits 999 quantiles per
row (``q001`` .. ``q999``, levels ``i / 1000``), which the wrapper converts into
a ``DistributionPrediction`` like the other multi-quantile heads.

Model configuration is the library default. In v2 that means
``enhance="binary,multiclass"``: the classifier's binary/multiclass arms are on
and the regression arm is off (``EnhanceConfig.for_regression`` returns ``None``
unless ``"regression"`` is named), so regression runs the plain recipe — which
is what this benchmark wants. Nothing here overrides ``enhance``.

The one thing the wrapper declares is the **categorical columns**. Left alone,
``preprocess="auto"`` infers types with a rule the benchmark cannot rely on: an
object column whose cells mostly parse as numbers is typed numeric, which
under-detects exactly the tables whose categories are stored as numeric strings.
The wrapper therefore passes the benchmark's own split (``category`` dtype
columns under ``supports_categorical = True``) to the estimator as
``cat_indices``, matching the official TALENT regression harness, which hands
the estimator a pre-typed frame and never lets ``auto`` discover categories.

Provenance (single source of truth — see the constants below):

* Code:  ``CODE_URL`` at ``CODE_COMMIT`` (pinned).
* Model: ``HF_REPO_ID`` / ``HF_FILENAME`` / ``HF_REVISION`` (pinned).
* Paper: arXiv:2609.03880.
* License: Apache-2.0.

Installation (either works — a local checkout wins if present):

    # Option A — pip, pinned to the submitted commit:
    pip install "Xiaomi-TabLDM @ git+<CODE_URL>@<CODE_COMMIT>"

    # Option B — local checkout under additional_models/:
    git clone <CODE_URL> additional_models/tabldm_v2

The v2 tree also ships the v1 estimators, so it satisfies the ``tabldm_v1``
entry too; the two cannot be installed side by side because both distributions
are named ``Xiaomi-TabLDM``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

from .base import DistributionPrediction, ProbabilisticWrapper
from .quantile_based import quantiles_to_distribution

# ---------------------------------------------------------------------------
# Model provenance — keep in sync with the submission and the public release.
# ---------------------------------------------------------------------------

#: Git repository holding the submitted v2 code.
CODE_URL = "https://github.com/xiaomi-research/xiaomi-tabldm"

#: Exact commit the submitted results were produced with.
CODE_COMMIT = "13cc68eb5f6053eeda40568790f8d46043a0e9ba"

#: Hugging Face checkpoint (pinned to the commit holding ``checkpoints/v2``).
HF_REPO_ID = "occams/Xiaomi-TabLDM"
HF_FILENAME = "checkpoints/v2/reg_v2.ckpt"
HF_REVISION = "c93f4fefab4994b6abab8e1f6ef8099ad1cd5ae5"

#: Environment variable holding a local v2 regression checkpoint.
CKPT_ENV = "TABLDM_V2_CKPT"

#: Environment variable holding the directory that *contains* the ``tabldm``
#: package (not the ``v2`` subpackage), for offline/local checkouts.
REPO_ENV = "TABLDM_REPO"

# q001..q999 in ``v2/_model/tabular_model.py`` are levels i/1000; the recipe
# applies SortQuantiles, so the matrix is already monotone.
QUANTILE_LEVELS = np.linspace(0.001, 0.999, 999)

# Prefer a local checkout of the v2 tree when present so the benchmark can run
# offline or against an edited source tree. This file is
# <repo>/scoringbench/univariate/wrappers/tabldm_v2.py, so parents[3] is the
# repo root. The importable package name is ``tabldm`` either way.
_repo_root = Path(__file__).resolve().parents[3]
for _candidate in (
    Path(os.environ.get(REPO_ENV)) if os.environ.get(REPO_ENV) else None,
    _repo_root / "additional_models" / "tabldm_v2",
    _repo_root / "additional_models" / "tabldm_v2" / "src",
    _repo_root / "additional_models" / "xiaomi-tabldm",
    _repo_root / "additional_models" / "xiaomi-tabldm" / "src",
):
    if _candidate and (_candidate / "tabldm").is_dir() and str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))


def resolve_tabldm_v2_checkpoint() -> str:
    """Locate the v2 regression checkpoint.

    Order: ``$TABLDM_V2_CKPT`` (a file), a local default under
    ``additional_models/``, then the pinned Hugging Face Hub file. Raises
    ``FileNotFoundError`` with an actionable message if none of those resolve.
    """
    val = os.environ.get(CKPT_ENV)
    if val and os.path.isfile(val):
        return val

    for rel in ("tabldm_v2/reg_v2.ckpt", "xiaomi-tabldm/reg_v2.ckpt"):
        local = _repo_root / "additional_models" / rel
        if local.is_file():
            return str(local)

    if HF_REPO_ID and HF_FILENAME:
        from huggingface_hub import hf_hub_download

        return hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=HF_FILENAME,
            revision=HF_REVISION,
        )

    raise FileNotFoundError(
        "Could not resolve a TabLDM v2 regression checkpoint. Set "
        f"${CKPT_ENV} to a local .ckpt, or set HF_REPO_ID/HF_FILENAME/"
        "HF_REVISION in scoringbench/univariate/wrappers/tabldm_v2.py."
    )


def categorical_positions(X) -> list[int]:
    """Positions of the columns ScoringBench treats as categorical.

    Under ``supports_categorical = True`` those arrive as pandas ``category``
    dtype. Anything else non-numeric (object, bool) is treated the same way, so
    a direct caller passing an unencoded frame gets the same split.
    """
    import pandas as pd

    df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X))
    return [
        j
        for j, col in enumerate(df.columns)
        if not pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_bool_dtype(df[col])
    ]


class TabLDMv2Wrapper(ProbabilisticWrapper):
    """ScoringBench adapter around ``TabLDMv2Regressor`` using default parameters.

    Every modelling knob keeps its library default (notably
    ``enhance="binary,multiclass"``, whose regression arm is inactive, and
    ``preprocess="auto"``, which encodes the table itself). The declared
    categorical columns are passed as ``cat_indices`` so the split is decided
    outside the model.

    ``predict`` returns the distribution mean (``output_type="mean"``).
    ``predict_distribution`` reads the regressor's quantile table
    (``_predict_table``, ``[n_samples, 999]`` in the target's own scale) and
    converts it into a ``DistributionPrediction`` through the shared
    multi-quantile constructor, reporting ``q.mean(axis=1)`` as the point
    prediction (so RMSE uses that mean and MAE the histogram median).
    """

    # Categorical columns are handed over as ``category`` dtype so the wrapper,
    # not the model's ``auto`` type inference, decides which columns they are.
    supports_categorical = True

    def __init__(
        self,
        model_path: str | None = None,
        device: str = "cuda:0",
        cat_indices=None,
    ):
        model_path = model_path or resolve_tabldm_v2_checkpoint()
        if not Path(model_path).is_file():
            raise FileNotFoundError(
                f"TabLDM v2 checkpoint not found: {model_path}. Set ${CKPT_ENV} "
                "to a local .ckpt or pin HF_REPO_ID/HF_FILENAME/HF_REVISION."
            )
        try:
            from tabldm import TabLDMv2Regressor
        except ImportError as exc:  # pragma: no cover - environment problem
            raise ImportError(
                "Cannot import `tabldm`. Install the pinned package (see the "
                "module docstring) or set TABLDM_REPO to the directory that "
                "contains the tabldm package."
            ) from exc

        # ``None`` = derive the positions from ``X`` in ``fit``; an explicit list
        # (including an empty one) is used verbatim.
        self._cat_indices = None if cat_indices is None else [int(i) for i in cat_indices]
        self._model = TabLDMv2Regressor(model_path=model_path, device=device)

    def fit(self, X, y) -> "TabLDMv2Wrapper":
        self._set_train_range(y)
        positions = self._cat_indices
        if positions is None:
            positions = categorical_positions(X)
        # Declared before fit: ``_prepare`` reads ``cat_indices`` once, and every
        # later predict goes through the already-fitted ``prep_``.
        self._model.set_params(cat_indices=positions or None)
        self._model.fit(X, y)
        return self

    def predict(self, X) -> np.ndarray:
        return np.asarray(
            self._model.predict(X, output_type="mean"), dtype=np.float64
        ).reshape(-1)

    def predict_distribution(self, X) -> DistributionPrediction:
        # The public predict() only exposes mean/median; the (n, 999) quantile
        # matrix is what the model actually predicts, so read it directly.
        q = np.asarray(self._model._predict_table(X), dtype=np.float64)
        if q.ndim != 2 or q.shape[1] != QUANTILE_LEVELS.size:
            raise ValueError(
                f"TabLDM v2 must return (n, {QUANTILE_LEVELS.size}) quantiles; got {q.shape}"
            )
        if not np.isfinite(q).all():
            raise ValueError("TabLDM v2 quantiles contain non-finite values.")
        q = np.sort(q, axis=1)
        return quantiles_to_distribution(
            q,
            QUANTILE_LEVELS,
            mean=q.mean(axis=1),
            train_range=self._y_train_range,
        )
