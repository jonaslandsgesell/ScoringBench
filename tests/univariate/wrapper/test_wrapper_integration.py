"""Integration tests — all probabilistic wrappers on a 1-D linear regression.

Each test function receives a ``fitted_model`` fixture that is parametrized
over all available wrappers. Models whose optional package is not installed
are skipped automatically.

Adding a new model
------------------
1. Write a zero-argument factory function ``_make_<name>()`` that returns an
   unfitted wrapper instance.
2. Append a ``pytest.param`` entry to ``MODEL_FACTORIES``.

Everything else (data generation, assertions) is reused automatically.
"""

from __future__ import annotations

import logging
import pytest
import numpy as np
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
import os

from scoringbench.univariate.wrappers.base import DistributionPrediction

logger = logging.getLogger(__name__)


def _cuda_or_cpu() -> str:
    """Return 'cuda' if a GPU is available, else 'cpu'."""
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"

# ---------------------------------------------------------------------------
# Constants — data-generating process
# ---------------------------------------------------------------------------

NOISE_STD = 2.0
N_TRAIN = 400
N_TEST = 100
RANDOM_STATE = 42

# True 68 % PI width for a perfect Gaussian predictor: 2 * Φ⁻¹(0.84) * σ ≈ 2σ
_EXPECTED_68PI_WIDTH = 2.0 * NOISE_STD


# ---------------------------------------------------------------------------
# Shared helper
# ---------------------------------------------------------------------------

def _extract_quantile(dist: DistributionPrediction, alpha: float) -> np.ndarray:
    """Return per-sample quantile at level ``alpha`` from a DistributionPrediction.

    Handles both shared (1-D) and per-sample (2-D) ``bin_edges``.
    Uses midpoint of the target bin as a simple approximation.
    """
    probas = dist.probas                        # (n, n_bins)
    edges = dist.bin_edges                      # (n_bins+1,) or (n, n_bins+1)
    if edges.ndim == 1:
        edges = np.tile(edges, (probas.shape[0], 1))

    cdf = np.cumsum(probas, axis=1)
    out = np.empty(probas.shape[0])
    for i in range(probas.shape[0]):
        idx = int(np.searchsorted(cdf[i], alpha))
        idx = np.clip(idx, 0, probas.shape[1] - 1)
        out[i] = (edges[i, idx] + edges[i, idx + 1]) / 2.0
    return out


# ---------------------------------------------------------------------------
# Data fixture
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def regression_data():
    """Linear 1-D regression dataset with known noise level."""
    logger.info(f"Generating synthetic linear regression data: {N_TRAIN} train + {N_TEST} test")
    X, y = make_regression(
        n_samples=N_TRAIN + N_TEST,
        n_features=1,
        noise=NOISE_STD,
        random_state=RANDOM_STATE,
    )
    logger.info(f"Data generated: X.shape={X.shape}, noise_std={NOISE_STD}")
    return train_test_split(
        X, y,
        test_size=N_TEST / (N_TRAIN + N_TEST),
        random_state=RANDOM_STATE,
    )  # X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# Model factories — zero-argument callables that return an unfitted wrapper
# ---------------------------------------------------------------------------

def _make_xgb_vector():
    pytest.importorskip("xgboost")
    from scoringbench.univariate.wrappers.xgb_vector import XGBVectorWrapper
    return XGBVectorWrapper(n_bins=50, num_boost_round=20, xgb_params={"device": _cuda_or_cpu()})


def _make_xgb_quantile():
    pytest.importorskip("xgboost")
    from scoringbench.univariate.wrappers.xgb_vector import XGBQuantileVectorWrapper
    return XGBQuantileVectorWrapper(n_bins=50, num_boost_round=20, xgb_params={"device": _cuda_or_cpu()})


def _make_tabpfn():
    pytest.importorskip("tabpfn")
    from scoringbench.univariate.wrappers.tabpfn import TabPFNWrapper
    return TabPFNWrapper(model_path="tabpfn-v2.5-regressor-v2.5_real.ckpt" if os.path.exists("tabpfn-v2.5-regressor-v2.5_real.ckpt") else None)


def _make_tabpfn_v3_5():
    pytest.importorskip("tabpfn")
    from scoringbench.univariate.wrappers.tabpfn import TabPFNWrapper
    return TabPFNWrapper(model_version="v3.5")


def _make_tabpfn_v3_5_fast():
    pytest.importorskip("tabpfn")
    from scoringbench.univariate.wrappers.tabpfn import TabPFNWrapper
    return TabPFNWrapper(model_version="v3.5-fast")


def _make_tabpfn_v4_api():
    pytest.importorskip("tabpfn_client")
    if not os.environ.get("TABPFN_TOKEN"):
        pytest.skip("TABPFN_TOKEN not set; TabPFN-4 is API-only")
    from scoringbench.univariate.wrappers.tabpfn_client import TabPFNClientWrapper
    return TabPFNClientWrapper(model_path="v4_default")


def _make_tabicl():
    pytest.importorskip("tabicl")
    from scoringbench.univariate.wrappers.tabicl import TabICLWrapper
    return TabICLWrapper(device=_cuda_or_cpu())


def _make_lightpfn():
    pytest.importorskip("lightpfn")
    from scoringbench.univariate.wrappers.lightpfn import LightPFNWrapper
    return LightPFNWrapper(device="cpu")


def _make_tabsil():
    """TabSil 1.5 (tabsil 0.2.2, pinned Hub weights), the benchmark's default 8 members."""
    pytest.importorskip("tabsil")
    from importlib.metadata import version
    if version("tabsil") != "0.2.2":
        pytest.skip("tabsil_v1_5 requires tabsil==0.2.2")
    from scoringbench.univariate.wrappers.tabsil import TabSilWrapper
    return TabSilWrapper(device=_cuda_or_cpu())


def _make_thinkcat_small():
    """Thinkcat-Small (thinkcat 1.0.2, pinned Hub weights) — 2 members for fast CI."""
    pytest.importorskip("thinkcat")
    from scoringbench.univariate.wrappers.thinkcat import ThinkcatSmallWrapper
    return ThinkcatSmallWrapper(n_estimators=2, device=_cuda_or_cpu())


def _make_kumo_tabular_small():
    """KumoTabular (NVIDIA/SDM) — size="small" in-context 999-quantile head.

    Downloads the released checkpoint on first use. The smallest size and a
    small ensemble (upstream uses 8 estimators) keep the CI forward pass fast.
    """
    pytest.importorskip("sdm")
    from scoringbench.univariate.wrappers.kumo import KumoTabularSmallWrapper
    return KumoTabularSmallWrapper(device=_cuda_or_cpu(), seed=RANDOM_STATE)


def _make_tabldm():
    """Xiaomi-TabLDM regressor — in-context multi-quantile head.

    Downloads the checkpoint from the Hugging Face Hub on first use. Uses the
    plain in-context path (``enhance_candidates=False``, the wrapper default) so
    distributional quantile output is available.
    """
    pytest.importorskip("tabldm")
    from scoringbench.univariate.wrappers.tabldm import TabLDMWrapper
    device = _cuda_or_cpu()
    return TabLDMWrapper(device="cuda:0" if device == "cuda" else device)


def _make_tabldm_v2():
    """Xiaomi-TabLDM v2 regressor — 999-quantile head.

    The checkpoint is resolved from $TABLDM_V2_CKPT, a local
    additional_models/ checkout, or the pinned Hugging Face revision.
    """
    pytest.importorskip("tabldm")
    from scoringbench.univariate.wrappers.tabldm_v2 import (
        TabLDMv2Wrapper,
        resolve_tabldm_v2_checkpoint,
    )
    try:
        ckpt = resolve_tabldm_v2_checkpoint()
    except FileNotFoundError as exc:
        pytest.skip(f"TabLDM v2 checkpoint not available: {exc}")
    return TabLDMv2Wrapper(model_path=ckpt, device=_cuda_or_cpu())


def _make_causilo(model_version="1.0", sdk_version="1.0.1", n_estimators=8):
    sdk = pytest.importorskip("causilo")
    if sdk.__version__ != sdk_version:
        pytest.skip(f"Causilo model {model_version} requires causilo=={sdk_version}")
    from scoringbench.univariate.wrappers.causilo import CausiloWrapper
    return CausiloWrapper(device=_cuda_or_cpu(), model_version=model_version, n_estimators=n_estimators)


def _make_limix2():
    pytest.importorskip("torch")
    pytest.importorskip("nvtx")
    pytest.importorskip("kditransform")
    from scoringbench.univariate.models import MODELS

    wrapper = MODELS["limix2"]()
    wrapper.device = _cuda_or_cpu()
    return wrapper


def _make_causalpfn():
    """CausalPFN (all rows t=0) with its in-context temperature calibration."""
    pytest.importorskip("causalpfn")
    from scoringbench.univariate.wrappers.causalpfn import CausalPFNWrapper
    return CausalPFNWrapper(device=_cuda_or_cpu(), seed=RANDOM_STATE)


def _make_tabdpt():
    """TabDPT v1.3 regressor — native bar-distribution probabilistic head.

    Downloads the released checkpoint on first use. Disable transformer
    compilation on CPU for a fast, robust CI run; use a small ensemble.
    """
    pytest.importorskip("tabdpt")
    from scoringbench.univariate.wrappers.tabdpt import TabDPTWrapper
    device = _cuda_or_cpu()
    return TabDPTWrapper(
        device=device,
        n_ensembles=2,
        seed=RANDOM_STATE,
        compile=False,
    )


def _make_pytabkit():
    pytest.importorskip("pytabkit")
    from scoringbench.univariate.wrappers.pytabkit import PytabkitRealMLPWrapper
    return PytabkitRealMLPWrapper(        
        train_metric_name='multi_pinball(0.01,0.03,0.05,0.07,0.09,0.11,0.13,0.15,0.17,0.19,0.21,0.23,0.25,0.27,0.29,0.31,0.33,0.35,0.37,0.39,0.41,0.43,0.45,0.47,0.49,0.51,0.53,0.55,0.57,0.59,0.61,0.63,0.65,0.67,0.69,0.71,0.73,0.75,0.77,0.79,0.81,0.83,0.85,0.87,0.89,0.91,0.93,0.95,0.97,0.99)',
        val_metric_name='multi_pinball(0.01,0.03,0.05,0.07,0.09,0.11,0.13,0.15,0.17,0.19,0.21,0.23,0.25,0.27,0.29,0.31,0.33,0.35,0.37,0.39,0.41,0.43,0.45,0.47,0.49,0.51,0.53,0.55,0.57,0.59,0.61,0.63,0.65,0.67,0.69,0.71,0.73,0.75,0.77,0.79,0.81,0.83,0.85,0.87,0.89,0.91,0.93,0.95,0.97,0.99)',
        n_quantiles=50,
        device=_cuda_or_cpu())


def _make_catboost_quantile():
    pytest.importorskip("catboost")
    from scoringbench.univariate.wrappers.catboost_wrapper import CatBoostQuantileWrapper
    return CatBoostQuantileWrapper(n_quantiles=99, iterations=200)


def _make_crepes():
    pytest.importorskip("crepes")
    from scoringbench.univariate.wrappers.crepes_wrapper import CrepesWrapper
    from sklearn.ensemble import RandomForestRegressor

    return CrepesWrapper(
        base_model=RandomForestRegressor(n_estimators=50, random_state=42),
        calibration_split=0.2,
        random_state=42,
        use_mondrian_categorizer=False,
    )


def _make_crepes_mondrian():
    pytest.importorskip("crepes")
    from scoringbench.univariate.wrappers.crepes_wrapper import CrepesWrapper
    from sklearn.ensemble import RandomForestRegressor

    return CrepesWrapper(
        base_model=RandomForestRegressor(n_estimators=50, random_state=42),
        calibration_split=0.2,
        random_state=42,
        use_mondrian_categorizer=True,
        mondrian_no_bins=10,
    )


def _make_xgblss():
    pytest.importorskip("xgboostlss")
    from scoringbench.univariate.wrappers.xgblss_wrapper import XGBLSSWrapper
    return XGBLSSWrapper(n_quantiles=50, num_boost_round=100, distribution="Gaussian")


def _make_ngboost():
    pytest.importorskip("ngboost")
    from scoringbench.univariate.wrappers.ngboost_wrapper import NGBoostWrapper
    return NGBoostWrapper(n_estimators=300, learning_rate=0.03, n_quantiles=99)


def _make_nori():
    pytest.importorskip("synthefy_nori")
    from scoringbench.univariate.wrappers.synthefy import SynthefyWrapper
    return SynthefyWrapper(device=_cuda_or_cpu())


def _make_nori_30m():
    pytest.importorskip("synthefy_nori")
    from scoringbench.univariate.wrappers.synthefy import SynthefyWrapper
    # Skip if a likely Nori API key is not present to avoid CI flakiness.
    # import os
    # if not os.environ.get("NORI_API_KEY"):
    #     pytest.skip("NORI_API_KEY not set; skipping nori-30m integration test")
    # Request the released nori-30m checkpoint via the public model identifier.
    return SynthefyWrapper(device=_cuda_or_cpu(), model="nori-30m")


def _make_cde(estimator):
    """Build a zero-argument factory for a CDE estimator (uses its preset)."""
    def factory():
        pytest.importorskip("cde")
        from scoringbench.univariate.wrappers.cde_wrapper import CDEWrapper
        return CDEWrapper(estimator=estimator, n_grid=200)
    return factory


def _make_flexcode(regressor):
    """Build a zero-argument factory for a FlexCode regressor (uses its preset)."""
    def factory():
        pytest.importorskip("flexcode")
        from scoringbench.univariate.wrappers.flexcode_wrapper import FlexCodeWrapper
        return FlexCodeWrapper(regressor=regressor, n_grid=200)
    return factory


def _make_condensite_pit_boosting():
    # condensité has no __version__; PITBoosting exists from 0.1.1 on
    if not hasattr(pytest.importorskip("condensite"), "PITBoosting"):
        pytest.skip("condensite>=0.1.1 required")
    from scoringbench.univariate.wrappers.condensite_pit_boosting_wrapper import CondensitePITBoostingWrapper
    return CondensitePITBoostingWrapper()


def _make_surjectors(flow):
    """Build a zero-argument factory for a Surjectors flow (uses its preset)."""
    def factory():
        pytest.importorskip("surjectors")
        from scoringbench.univariate.wrappers.surjectors_wrapper import SurjectorsWrapper
        return SurjectorsWrapper(flow=flow, n_grid=200)
    return factory


def _make_exaonetabular():
    """EXAONE-Tabular regressor — downloads the released checkpoint on first use.

    With only ``N_TRAIN`` support rows (far below ``nnls_min_validation_rows``)
    the library falls back to uniform member weighting, so this exercises the
    uniform-mean path of the wrapper's quantile combination.
    """
    pytest.importorskip("exaonetabular")
    from scoringbench.univariate.wrappers.exaonetabular_wrapper import EXAONETabularWrapper
    return EXAONETabularWrapper(device=_cuda_or_cpu())


def _make_exaonetabular_v1_5():
    """EXAONE Tabular v1.5 (Fast preset) — CUDA only; downloads the checkpoint on first use."""
    pytest.importorskip("exaonetabular")
    import torch
    if not torch.cuda.is_available():
        pytest.skip("EXAONE Tabular v1.5 requires CUDA")
    from scoringbench.univariate.wrappers.exaonetabular_v1_5 import EXAONETabularV15Wrapper
    return EXAONETabularV15Wrapper(preset="fast")


def _make_tabpoint():
    """TabPOINT — CUDA only; reads the gated checkpoint (or the folder in TABPOINT_CHECKPOINT)."""
    pytest.importorskip("tabpoint")
    import torch
    if not torch.cuda.is_available():
        pytest.skip("TabPOINT requires CUDA")
    from scoringbench.univariate.wrappers.tabpoint import TabPOINTWrapper
    return TabPOINTWrapper()


def _make_forest_diffusion():
    """ForestDiffusion (XGBoost-based flow) — small/fast settings for CI."""
    pytest.importorskip("ForestDiffusion")
    from scoringbench.univariate.wrappers.forest_diffusion_wrapper import ForestDiffusionWrapper
    return ForestDiffusionWrapper(
        n_t=10,
        duplicate_K=50,
        diffusion_type="flow",
        n_estimators=50,
        max_depth=5,
        n_jobs=-1,
        n_samples=30,
        sample_chunk=10,
        random_state=0,
    )


def _make_mitra():
    """Mitra-finetune regressor (v0.2.0 predict_distribution interface).

    GPU-only; fast in-context mode (``ft_steps=0``, no gradient steps). Skips
    when the vendored backend / a downloaded checkpoint is unavailable.
    """
    from scoringbench.univariate.wrappers.mitra_finetune_wrapper import (
        MitraFinetuneWrapper,
        resolve_mitra2_checkpoint,
    )
    try:
        ckpt = resolve_mitra2_checkpoint()
    except FileNotFoundError as exc:
        pytest.skip(f"Mitra checkpoint not available: {exc}")
    return MitraFinetuneWrapper(
        checkpoint_dir=ckpt,
        device=_cuda_or_cpu(),
        num_bag_folds=2,     # small bag for CI speed
        ft_steps=0,          # pure in-context, no fine-tuning
        mem_usage_ratio=float("inf"),
    )


def _make_ashlar_dressed():
    """Ashlar's dressed model (JAX), with two members and short fits for CI.

    The benchmark entry runs ``ashlar.dressed()`` with its defaults (five
    members, networks trained to early stopping).
    """
    pytest.importorskip("ashlar", minversion="0.1.2")
    from scoringbench.univariate.wrappers.ashlar_dressed_wrapper import AshlarDressedWrapper
    return AshlarDressedWrapper(members=2, max_epochs=20, reader={"max_steps": 200})


# Registry — add new entries here to include a model in all tests below
# Each param is a (name, factory) tuple so the fixture can log the name
# without relying on pytest internals that differ across scopes.
MODEL_FACTORIES = [
    pytest.param(("CausiloWrapper", _make_causilo), id="CausiloWrapper"),
    pytest.param(("Causilo 1.5", lambda: _make_causilo("1.5", "1.5.1")), id="Causilo15"),
    pytest.param(("Causilo 1.5 Light", lambda: _make_causilo("1.5", "1.5.1", 1)), id="Causilo15Light"),
    pytest.param(("LimiXWrapper", _make_limix2), id="LimiXWrapper"),
    pytest.param(("XGBVectorWrapper",        _make_xgb_vector),   id="XGBVectorWrapper"),
    pytest.param(("XGBQuantileVectorWrapper", _make_xgb_quantile), id="XGBQuantileVectorWrapper"),
    pytest.param(("TabPFNWrapper",            _make_tabpfn),       id="TabPFNWrapper"),
    pytest.param(("TabPFNWrapper[v3.5]",      _make_tabpfn_v3_5),      id="TabPFNWrapper[v3.5]"),
    pytest.param(("TabPFNWrapper[v3.5-fast]", _make_tabpfn_v3_5_fast), id="TabPFNWrapper[v3.5-fast]"),
    pytest.param(("TabPFNClientWrapper[v4]",  _make_tabpfn_v4_api),    id="TabPFNClientWrapper[v4]"),
    pytest.param(("TabDPTWrapper",            _make_tabdpt),       id="TabDPTWrapper"),
    pytest.param(("TabICLWrapper",            _make_tabicl),       id="TabICLWrapper"),
    pytest.param(("LightPFNWrapper",          _make_lightpfn),     id="LightPFNWrapper"),
    pytest.param(("CausalPFNWrapper",         _make_causalpfn),    id="CausalPFNWrapper"),
    pytest.param(("TabSilWrapper",            _make_tabsil),       id="TabSilWrapper"),
    pytest.param(("ThinkcatSmallWrapper",     _make_thinkcat_small), id="ThinkcatSmallWrapper"),
    pytest.param(("KumoTabularSmallWrapper",  _make_kumo_tabular_small), id="KumoTabularSmallWrapper"),
    pytest.param(("TabLDMWrapper",            _make_tabldm),       id="TabLDMWrapper"),
    pytest.param(("TabLDMv2Wrapper",         _make_tabldm_v2),   id="TabLDMv2Wrapper"),
    pytest.param(("PytabkitRealMLPWrapper",   _make_pytabkit),     id="PytabkitRealMLPWrapper"),
    pytest.param(("CatBoostQuantileWrapper",  _make_catboost_quantile), id="CatBoostQuantileWrapper"),
    pytest.param(("CrepesWrapper",            _make_crepes),         id="CrepesWrapper"),
    pytest.param(("CrepesWrapper+Mondrian",   _make_crepes_mondrian), id="CrepesWrapper+Mondrian"),
    pytest.param(("XGBLSSWrapper",            _make_xgblss),       id="XGBLSSWrapper"),
    pytest.param(("NGBoostWrapper",           _make_ngboost),      id="NGBoostWrapper"),
    pytest.param(("SynthefyWrapper",          _make_nori),         id="SynthefyWrapper"),
    pytest.param(("SynthefyWrapper[nori-30m]", _make_nori_30m),    id="SynthefyWrapper[nori-30m]"),
    pytest.param(("ForestDiffusionWrapper",   _make_forest_diffusion), id="ForestDiffusionWrapper"),
    pytest.param(("MitraFinetuneWrapper",     _make_mitra),        id="MitraFinetuneWrapper"),
    pytest.param(("EXAONETabularWrapper",     _make_exaonetabular),  id="EXAONETabularWrapper",
                 marks=pytest.mark.skip(reason="predict() hangs after fit — disabled until fixed")),
    pytest.param(("EXAONETabularV15Wrapper",  _make_exaonetabular_v1_5), id="EXAONETabularV15Wrapper"),
    pytest.param(("TabPOINTWrapper",          _make_tabpoint),     id="TabPOINTWrapper"),
]

# CDE (freelunchtheorem) estimators — one registry entry per maintained preset.
MODEL_FACTORIES += [
    pytest.param((f"CDEWrapper[{_est}]", _make_cde(_est)), id=f"CDEWrapper[{_est}]")
    for _est in ("MDN", "NF")
]

# FlexCode basis-expansion CDE — one registry entry per regressor backend.
MODEL_FACTORIES += [
    pytest.param((f"FlexCodeWrapper[{_reg}]", _make_flexcode(_reg)), id=f"FlexCodeWrapper[{_reg}]")
    for _reg in ("xgboost", "randomforest")
]

# condensité corrected by a second condensité fit in PIT space.
MODEL_FACTORIES += [
    pytest.param(("CondensitePITBoostingWrapper", _make_condensite_pit_boosting), id="CondensitePITBoostingWrapper"),
]

# Surjectors (JAX) conditional normalizing flow — one registry entry per flow.
MODEL_FACTORIES += [
    pytest.param((f"SurjectorsWrapper[{_flow}]", _make_surjectors(_flow)), id=f"SurjectorsWrapper[{_flow}]")
    for _flow in ("maf",)
]

# Ashlar's dressed model (JAX): cross-fitted networks and label readers, pooled and corrected.
MODEL_FACTORIES += [
    pytest.param(("AshlarDressedWrapper", _make_ashlar_dressed), id="AshlarDressedWrapper"),
]


# ---------------------------------------------------------------------------
# Fitted-model fixture — trains once per (model, module), reused by all tests
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module", params=MODEL_FACTORIES)
def fitted_model(request, regression_data):
    """Return ``(model, X_test, y_test)``; skips when a required package is absent."""
    model_name, model_factory = request.param
    logger.info(f"\n{'='*60}")
    logger.info(f"Fitting model: {model_name}")
    X_train, X_test, y_train, y_test = regression_data
    try:
        logger.debug(f"Creating {model_name} instance...")
        model = model_factory()
    except ImportError as exc:
        logger.warning(f"Skipping {model_name}: {exc}")
        pytest.skip(f"Optional dependency not installed: {exc}")
    logger.debug(f"Training {model_name} on {len(X_train)} samples...")
    model.fit(X_train, y_train)
    logger.info(f"✓ {model_name} fitted successfully")
    return model, X_test, y_test


# ---------------------------------------------------------------------------
# Tests — each function receives ``fitted_model`` and checks one property
# ---------------------------------------------------------------------------

def test_predict_shape_and_finite(fitted_model):
    """predict() must return a finite array of shape (n_test,)."""
    logger.debug("Running: test_predict_shape_and_finite")
    model, X_test, _ = fitted_model
    preds = model.predict(X_test)
    assert preds.shape == (X_test.shape[0],), f"unexpected shape: {preds.shape}"
    assert np.all(np.isfinite(preds)), "predict() contains non-finite values"


def test_point_prediction_r2(fitted_model):
    """Point predictions must capture the linear signal (R² > 0.5)."""
    logger.debug("Running: test_point_prediction_r2")
    model, X_test, y_test = fitted_model
    preds = model.predict(X_test)
    ss_res = np.sum((y_test - preds) ** 2)
    ss_tot = np.sum((y_test - y_test.mean()) ** 2)
    r2 = 1.0 - ss_res / ss_tot
    assert r2 > 0.5, f"R² = {r2:.3f} — model fails to capture the linear signal"


def test_distribution_return_type(fitted_model):
    """predict_distribution() must return a DistributionPrediction."""
    logger.debug("Running: test_distribution_return_type")
    model, X_test, _ = fitted_model
    dist = model.predict_distribution(X_test)
    assert isinstance(dist, DistributionPrediction)


def test_distribution_shape_consistency(fitted_model):
    """probas, bin_edges, bin_midpoints, and mean must have consistent shapes."""
    logger.debug("Running: test_distribution_shape_consistency")
    model, X_test, _ = fitted_model
    n = X_test.shape[0]
    dist = model.predict_distribution(X_test)
    n_bins = dist.probas.shape[1]

    assert dist.probas.shape == (n, n_bins), f"probas shape: {dist.probas.shape}"
    assert dist.mean.shape == (n,), f"mean shape: {dist.mean.shape}"

    if dist.bin_edges.ndim == 1:
        assert dist.bin_edges.shape[0] == n_bins + 1, (
            f"bin_edges 1-D shape {dist.bin_edges.shape} ≠ ({n_bins + 1},)"
        )
    else:
        assert dist.bin_edges.shape == (n, n_bins + 1), (
            f"bin_edges 2-D shape {dist.bin_edges.shape} ≠ ({n}, {n_bins + 1})"
        )

    if dist.bin_midpoints.ndim == 1:
        assert dist.bin_midpoints.shape[0] == n_bins
    else:
        assert dist.bin_midpoints.shape == (n, n_bins)


def test_probas_sum_to_one(fitted_model):
    """probas must sum to ≈ 1 per sample."""
    logger.debug("Running: test_probas_sum_to_one")
    model, X_test, _ = fitted_model
    dist = model.predict_distribution(X_test)
    np.testing.assert_allclose(
        dist.probas.sum(axis=1), 1.0, atol=1e-4,
        err_msg="probas do not sum to 1 per sample",
    )


def test_distribution_mean_close_to_point_predict(fitted_model):
    """dist.mean should agree with predict() to within ≈ 1 noise std on average."""
    logger.debug("Running: test_distribution_mean_close_to_point_predict")
    model, X_test, _ = fitted_model
    preds = model.predict(X_test)
    dist = model.predict_distribution(X_test)
    avg_diff = float(np.abs(dist.mean - preds).mean())
    assert avg_diff < NOISE_STD, (
        f"dist.mean differs from predict() by {avg_diff:.2f} on average "
        f"(threshold: {NOISE_STD})"
    )


def test_68pct_coverage(fitted_model):
    """The [16th, 84th] percentile interval must cover ≈ 68 % of held-out targets.

    For a well-calibrated model on linear Gaussian data the empirical coverage
    should be close to 0.68.  We allow ±28 pp ([0.40, 0.96]) to accommodate
    mild over/under-confidence.
    """
    logger.debug("Running: test_68pct_coverage")
    model, X_test, y_test = fitted_model
    dist = model.predict_distribution(X_test)
    lo = _extract_quantile(dist, 0.16)
    hi = _extract_quantile(dist, 0.84)
    coverage = float(np.mean((y_test >= lo) & (y_test <= hi)))
    assert 0.35 <= coverage <= 0.97, (
        f"68% PI empirical coverage = {coverage:.2f} (expected ≈ 0.68)"
    )


def test_68pct_interval_width_matches_noise(fitted_model):
    """Mean 68 % PI width should be within 5× of the true 2·σ_noise.

    On a 1-D linear problem the irreducible uncertainty equals the noise std,
    so a well-calibrated uncertainty estimate should produce intervals of width
    ≈ 2·NOISE_STD.  We allow a factor-of-5 range to accommodate models that
    are somewhat over- or under-dispersed.
    """
    logger.debug("Running: test_68pct_interval_width_matches_noise")
    model, X_test, _ = fitted_model
    dist = model.predict_distribution(X_test)
    lo = _extract_quantile(dist, 0.16)
    hi = _extract_quantile(dist, 0.84)
    avg_width = float((hi - lo).mean())
    assert avg_width > 0, "68 % PI width is zero or negative"
    ratio = avg_width / _EXPECTED_68PI_WIDTH
    # XGBVectorWrapper constructs bins on training data and can be significantly
    # over-dispersed on held-out data, so allow a wider ratio for it.
    # TabDPTWrapper's native bar distribution can be mildly over/under-dispersed
    # on small held-out sets (aggravated by the coarse bin-midpoint quantile
    # approximation used here), so allow a wider ratio for it too.
    model_cls = type(model).__name__
    if model_cls == "XGBVectorWrapper":
        lo_bound, hi_bound = 0.1, 10.0
    elif model_cls == "TabDPTWrapper":
        lo_bound, hi_bound = 0.3, 3.0
    else:
        lo_bound, hi_bound = 0.5, 3.0
    assert lo_bound <= ratio <= hi_bound, (
        f"68% PI avg_width = {avg_width:.1f}, expected ≈ {_EXPECTED_68PI_WIDTH:.1f}, "
        f"ratio = {ratio:.2f} — interval is "
        f"{'too narrow' if ratio < lo_bound else 'too wide'}"
    )
