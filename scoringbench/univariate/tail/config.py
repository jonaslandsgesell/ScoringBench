"""Tail track configuration: datasets, context sizes and the default model line-up."""

from pathlib import Path

# OpenML regression datasets with heavy upper tails and enough rows for a large fixed test set. Every dataset must
# pass .claude/skills/add-tail-dataset/scripts/check_tail_index.py: xi > 0 in the top 1% of its target.
# drop: columns that leak the target (repeat measurements, sums that contain it) or are free-text ids.
DATASETS = [
    {"name": "allstate_claims_severity", "id": 42571, "drop": []},
    {"name": "buzz_in_social_media_twitter", "id": 4549, "drop": []},
    {"name": "nyc_taxi_green_tip", "id": 42729, "drop": ["total_amount"]},
    {"name": "ukair_pm10", "id": 42207, "drop": ["datetime"]},
    {"name": "airlines_departure_delay", "id": 42721, "drop": []},   # signed target: early departures
]

# Zero-inflated claim and damage datasets of TabArena v0.2 from public sources, built with data-foundry by
# scripts/fetch_tail_zero_inflated.sh. The target is the curated one (often a rate per unit of exposure); the exposure
# weight is not used. Appended after the OpenML entries so that their --dataset_index stays the same.
ZERO_INFLATED_DIR = Path(__file__).resolve().parents[3] / "data" / "tail_zero_inflated"
DATASETS += [
    {"name": n, "source": "parquet", "path": str(ZERO_INFLATED_DIR / f"{n}.parquet"), "target_col": "target", "drop": []}
    for n in ("noaa_storm_events_damage", "frempl_french_motor_personal_line", "pricing_game_2017_french_mtpl",
              "pricing_game_2016_french_fleet", "australian_vehicle_insurance_2004_2005")
]

CONTEXT_SIZE: int = 1_000   # training rows per draw
N_DRAWS: int = 10           # context draws per dataset; stored as ``fold``
N_TEST: int = 50_000        # fixed test rows, disjoint from every context
SCORE_CHUNK: int = 2_000    # test rows scored at once, to bound memory; prediction is one call per model
MIN_EXCEEDANCES: int = 20   # a threshold score of a draw is NaN when fewer test rows lie beyond the threshold
# Thresholds are named <side>_<u>: right scores the tail above u, left the tail below u.
SCORED_THRESHOLDS = ("right_q99", "right_cond", "left_q01", "left_cond")   # twcrps_<side>_<u>
SMOOTH_THRESHOLDS = ("right_q99", "left_q01")                               # twcrps_<side>_<u>_smooth
CALIBRATION_THRESHOLDS = ("right_q99", "left_q01")                          # tailcal_occurrence_<side>_<u>, tailcal_severity_<side>_<u>
FZ0_THRESHOLDS = {"right": "right_q99", "left": "left_q01"}   # fz0_<side> is NaN when this one is
BO_K_FRACTIONS = (0.001, 0.002, 0.005, 0.01)   # k/N of the upper order statistics scored by pareto_logs, owcrps, owcrps_brier
ATOM_MIN_SHARE: float = 0.05   # a training value is an atom when at least this share of training targets equals it

# A short line-up of MODELS keys, so a full run stays affordable: two TabPFN versions, another
# in-context learner, and two tree/boosting baselines with a quantile and a parametric (Gaussian) tail.
MODELS = ["tabpfn_v4_api", "tabpfn_v3_5", "tabiclv2", "catboost_quantile", "ngboost_gaussian"]
