"""Probabilistic model wrappers for ScoringBench.

Re-exports all wrappers for backward compatibility. Individual wrappers
live in their own sub-modules:

    wrappers/base.py                  — DistributionPrediction, ProbabilisticWrapper
    wrappers/tabpfn.py                — TabPFNWrapper
    wrappers/tabpfn_client.py         — TabPFNClientWrapper (hosted API, e.g. TabPFN-4)
    wrappers/tabicl.py                — TabICLWrapper
    wrappers/xgb_vector.py            — XGBVectorWrapper
    wrappers/synthefy.py              — SynthefyWrapper

One source adapter per forecast type, each a thin front-end to the matching
``DistributionPrediction`` constructor:

    wrappers/quantile_based.py        — quantiles_to_distribution
    wrappers/sample_based.py          — samples_to_distribution, SampleBasedWrapper
    wrappers/density_based.py         — grid_density_to_distribution
"""

from .base import (
    DistributionPrediction,
    DistributionPredictionView,
    ProbabilisticWrapper,
)
from .density_based import grid_density_to_distribution  # noqa: F401
from .quantile_based import quantiles_to_distribution  # noqa: F401
from .sample_based import (  # noqa: F401
    SampleBasedWrapper,
    samples_to_distribution,
)

# Heavy model wrappers: import if their backing library is present, else expose
# the name as None so the package (and run_bench_regression.py's import list)
# loads without every competitor's stack installed. Only the models actually
# referenced in MODELS need their library at run time.
_OPTIONAL = [
    ("CausiloWrapper", "causilo"),
    ("SynthefyWrapper", "synthefy"),
    ("TabPFNWrapper", "tabpfn"), ("FinetuneTabPFNWrapper", "tabpfn"),
    ("TabPFNClientWrapper", "tabpfn_client"),
    ("TabDPTWrapper", "tabdpt"),
    ("TabICLWrapper", "tabicl"), ("FinetuneTabICLWrapper", "tabicl"),
    ("KumoTabularWrapper", "kumo"),
    ("KumoTabularSmallWrapper", "kumo"),
    ("KumoTabularMediumWrapper", "kumo"),
    ("KumoTabularLargeWrapper", "kumo"),
    ("TabLDMWrapper", "tabldm"),
    ("TabLDMv2Wrapper", "tabldm_v2"),
    ("XGBVectorWrapper", "xgb_vector"), ("XGBQuantileVectorWrapper", "xgb_vector"),
    ("XGBLSSWrapper", "xgblss_wrapper"), ("CatBoostQuantileWrapper", "catboost_wrapper"),
    ("CrepesWrapper", "crepes_wrapper"),
    ("PytabkitRealMLPWrapper", "pytabkit"), ("PytabkitRealMLPHPOWrapper", "pytabkit"),
    ("PytabkitTabMDWrapper", "pytabkit"), ("PytabkitTabMHPOWrapper", "pytabkit"),
    ("NGBoostWrapper", "ngboost_wrapper"),
    ("NFlowsWrapper", "nflows_wrapper"),
    ("BARTWrapper", "bart_wrapper"),
    ("ForestDiffusionWrapper", "forest_diffusion_wrapper"),
    ("CDEWrapper", "cde_wrapper"),
    ("FlexCodeWrapper", "flexcode_wrapper"),
    ("CondensitePITBoostingWrapper", "condensite_pit_boosting_wrapper"),
    ("SurjectorsWrapper", "surjectors_wrapper"),
    ("EXAONETabularWrapper", "exaonetabular_wrapper"),
    ("EXAONETabularV15Wrapper", "exaonetabular_v1_5"),
    ("TabPOINTWrapper", "tabpoint"),
    ("LimiXWrapper", "limix"),
    ("MitraFinetuneWrapper", "mitra_finetune_wrapper"),
    ("AshlarDressedWrapper", "ashlar_dressed_wrapper"),
    ("LightPFNWrapper", "lightpfn"),
    ("CausalPFNWrapper", "causalpfn"),
    ("ZitraTabWrapper", "zitra_tab"),
    ("TabSilWrapper", "tabsil"),
    ("ThinkcatSmallWrapper", "thinkcat"),
]
for _name, _mod in _OPTIONAL:
    try:
        _m = __import__(
            f"scoringbench.univariate.wrappers.{_mod}", fromlist=[_name]
        )
        globals()[_name] = getattr(_m, _name)
    except Exception:
        globals()[_name] = None

# Pure-python helper (no heavy deps): resolve the Mitra-2 checkpoint directory.
try:
    from .mitra_finetune_wrapper import resolve_mitra2_checkpoint  # noqa: F401
except Exception:
    resolve_mitra2_checkpoint = None  # type: ignore[assignment]

# Pure-python helper (no heavy deps): resolve the TabLDM v2 checkpoint.
try:
    from .tabldm_v2 import resolve_tabldm_v2_checkpoint  # noqa: F401
except Exception:
    resolve_tabldm_v2_checkpoint = None  # type: ignore[assignment]

__all__ = [
    "CausiloWrapper",
    "SynthefyWrapper",
    "DistributionPrediction",
    "DistributionPredictionView",
    "ProbabilisticWrapper",
    "SampleBasedWrapper",
    "quantiles_to_distribution",
    "samples_to_distribution",
    "grid_density_to_distribution",
    "TabPFNWrapper",
    "FinetuneTabPFNWrapper",
    "TabPFNClientWrapper",
    "TabDPTWrapper",
    "TabICLWrapper",
    "FinetuneTabICLWrapper",
    "KumoTabularWrapper",
    "KumoTabularSmallWrapper",
    "KumoTabularMediumWrapper",
    "KumoTabularLargeWrapper",
    "TabLDMWrapper",
    "TabLDMv2Wrapper",
    "XGBVectorWrapper",
    "XGBQuantileVectorWrapper",
    "XGBLSSWrapper",
    "PytabkitRealMLPWrapper",
    "PytabkitRealMLPHPOWrapper",
    "PytabkitTabMDWrapper",
    "PytabkitTabMHPOWrapper",
    "CatBoostQuantileWrapper",
    "CrepesWrapper",
    "NGBoostWrapper",
    "NFlowsWrapper",
    "BARTWrapper",
    "ForestDiffusionWrapper",
    "CDEWrapper",
    "FlexCodeWrapper",
    "CondensitePITBoostingWrapper",
    "SurjectorsWrapper",
    "EXAONETabularWrapper",
    "EXAONETabularV15Wrapper",
    "TabPOINTWrapper",
    "LimiXWrapper",
    "MitraFinetuneWrapper",
    "AshlarDressedWrapper",
    "LightPFNWrapper",
    "CausalPFNWrapper",
    "ZitraTabWrapper",
    "TabSilWrapper",
    "ThinkcatSmallWrapper",
    "resolve_mitra2_checkpoint",
]
