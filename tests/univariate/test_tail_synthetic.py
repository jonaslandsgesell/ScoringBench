"""Tail track on synthetic data with a known conditional law: the true law must win on every tail score.

Ported from TailBench's self-check. y = 2 x1 + x2^2 + exp(0.4 x3) eps. The true quantiles compete with
two wrong forecasts that agree with it up to q0.9:
- too light: the tail above q0.9 shrunk by 0.6;
- cry wolf: P(Y > u) inflated 5x, the law above u kept (Lerch et al. 2017).
Measured paired z at 50 000 test rows: cry wolf 16-69; too light 3.6-8.5, but only 2.0-3.8 for the
indicator twCRPS at q0.99, the least powerful score against a too-light tail.
"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from scoringbench.univariate.tail.metrics import fz0_shift, tail_calibration, tail_scores
from scoringbench.univariate.tail.runner import (accumulate_order_statistics, order_statistic_columns,
                                                 order_statistics, reference_u, smooth_sigmas)
from scoringbench.univariate.wrappers import DistributionPrediction

FAMILIES = {"lognormal": stats.lognorm(s=1.0), "gpd_0.5": stats.genpareto(c=0.5)}
LEVELS = np.r_[1e-6, 1e-5, 1e-4, 1e-3, 5e-3, np.linspace(0.01, 0.99, 99), 0.995, 0.999, 1 - 1e-4, 1 - 1e-5, 1 - 1e-6]
N_CTX, N_TEST = 1000, 50_000
MIN_Z = {**{("cry wolf q99", c): 10 for c in ("twcrps_right_q99", "twcrps_right_q99_smooth", "fz0_right")},
         ("cry wolf cond", "twcrps_right_cond"): 10, ("too light", "twcrps_right_q99"): 1.5,
         **{("too light", c): 3 for c in ("twcrps_right_q99_smooth", "twcrps_right_cond", "fz0_right")}}


def _data(eps, n, seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    mu, sg = 2 * X[:, 0] + X[:, 1] ** 2, np.exp(0.4 * X[:, 2])
    return pd.DataFrame(X, columns=[f"x{i}" for i in range(5)]), mu + sg * eps.rvs(size=n, random_state=rng), mu, sg


def _too_light(eps, mu, sg):
    q, q90 = mu[:, None] + sg[:, None] * eps.ppf(LEVELS), mu[:, None] + sg[:, None] * eps.ppf(0.9)
    return np.where(LEVELS > 0.9, q90 + 0.6 * (q - q90), q)


def _cry_wolf(eps, mu, sg, u):
    """(1 - w) F + w F(. | Y > u), with w chosen so that P(Y > u) is 5x the true one (capped below 1)."""
    p = np.clip(1 - eps.cdf((u - mu) / sg), 1e-12, 1 - 1e-12)[:, None]
    w = np.clip(4 * p / (1 - p), 0, 1 - 1e-9)
    Fu = 1 - p
    L = LEVELS[None, :]
    F = np.where(L <= (1 - w) * Fu, L / (1 - w), (L + w * Fu / p) / ((1 - w) + w / p))
    return mu[:, None] + sg[:, None] * eps.ppf(np.clip(F, 1e-15, 1 - 1e-15))


@pytest.fixture(scope="module", params=list(FAMILIES))
def case(request):
    eps = FAMILIES[request.param]
    X_ctx, y_ctx, _, _ = _data(eps, N_CTX, 1)
    X, y, mu, sg = _data(eps, N_TEST, 2)
    u = {"right_q99": np.full(N_TEST, np.quantile(y_ctx, 0.99)), "right_cond": reference_u(X_ctx, y_ctx, X, 0.95)}
    tr = (float(y_ctx.min()), float(y_ctx.max()))

    def dist(Q):
        return DistributionPrediction.from_multi_quantile(np.sort(Q, axis=1), LEVELS, train_range=tr)
    truth = dist(mu[:, None] + sg[:, None] * eps.ppf(LEVELS))
    wrong = {"too light": dist(_too_light(eps, mu, sg)),
             "cry wolf q99": dist(_cry_wolf(eps, mu, sg, u["right_q99"])),
             "cry wolf cond": dist(_cry_wolf(eps, mu, sg, u["right_cond"]))}
    sigma = {"right_q99": smooth_sigmas(y_ctx)["right_q99"]}
    score = lambda d: tail_scores(d, y, u, {"right": fz0_shift(y_ctx)}, sigma, [])
    return {"y": y, "u": u, "truth": truth, "wrong": wrong,
            "s_truth": score(truth), "s_wrong": {k: score(d) for k, d in wrong.items()}}


@pytest.mark.parametrize("wrong, cols", [
    ("too light", ["twcrps_right_q99", "twcrps_right_q99_smooth", "twcrps_right_cond", "fz0_right"]),
    ("cry wolf q99", ["twcrps_right_q99", "twcrps_right_q99_smooth", "fz0_right"]),
    ("cry wolf cond", ["twcrps_right_cond"]),
])
def test_truth_wins_every_tail_score(case, wrong, cols):
    for col in cols:
        d = case["s_wrong"][wrong][col] - case["s_truth"][col]
        z = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
        assert z > MIN_Z[wrong, col], f"{wrong} vs truth on {col}: paired z = {z:.1f}"


def test_tail_calibration_separates_the_forecasts(case):
    """Occurrence ratio near 1 for the truth, above 1 when too light, below 1 when crying wolf."""
    y = case["y"]

    def ratio(d, u):
        sf, pit = tail_calibration(d.native.bin_edges, d.native.probas, y, u)
        return (y > u).sum() / sf.sum(), pit[~np.isnan(pit)]
    for name in ("q99", "cond"):
        u = case["u"][f"right_{name}"]
        r, pit = ratio(case["truth"], u)
        assert 0.85 < r < 1.15, (name, r)
        assert stats.kstest(pit, "uniform").pvalue > 1e-3, name
        assert ratio(case["wrong"]["too light"], u)[0] > 1.15, name
        assert ratio(case["wrong"][f"cry wolf {name}"], u)[0] < 0.5, name


def test_order_statistic_scores_prefer_the_truth(case):
    """Bladt & Øhlenschlæger scores on the normalized upper order statistics: the true law beats the too-light tail."""
    y = case["y"]

    def scores(d):
        os_ = order_statistics(y)
        for s in range(0, len(y), 2000):
            nat = d.native
            rows = slice(s, s + 2000)
            e = nat.bin_edges[rows] if np.ndim(nat.bin_edges) == 2 else nat.bin_edges
            accumulate_order_statistics(os_, e, nat.probas[rows], y[rows])
        return order_statistic_columns(os_)
    truth, light = scores(case["truth"]), scores(case["wrong"]["too light"])
    assert set(truth) == {"pareto_logs_right"}
    for col in truth:
        assert np.isfinite(truth[col]) and truth[col] < light[col], (col, truth[col], light[col])


def test_cond_threshold_is_calibrated(case):
    """The cross-fitted u(x) is exceeded by about 5% of the test rows."""
    assert 0.035 < (case["y"] > case["u"]["right_cond"]).mean() < 0.065


def test_quantile_representation_reproduces_the_gaussian_crps():
    """The quantile-to-distribution conversion the scores read is accurate: CRPS against the closed form."""
    rng = np.random.default_rng(3)
    mu, sg = rng.normal(size=2000), np.exp(rng.normal(size=2000) * 0.3)
    y = mu + sg * rng.normal(size=2000)
    d = DistributionPrediction.from_multi_quantile(mu[:, None] + sg[:, None] * stats.norm.ppf(LEVELS), LEVELS,
                                                   train_range=(y.min(), y.max()))
    z = (y - mu) / sg
    crps = sg * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi))
    got = tail_scores(d, y, {"right_q99": np.full(len(y), 2.0)}, {"right": 1.0}, {"right_q99": 0.5}, [])["crps"]
    assert got.mean() == pytest.approx(crps.mean(), rel=1e-3)


def test_filtering_to_exceedances_rewards_crying_wolf(case):
    """Why every test row is scored: CRPS on the rows above u alone prefers the cry-wolf forecast
    (the forecaster's dilemma), while twCRPS on all rows prefers the truth."""
    from scoringbench.univariate.tail.metrics import twcrps
    y, u = case["y"], case["u"]["right_q99"]
    above = y > u

    def crps_above(d):
        return twcrps(d.native.bin_edges, d.native.probas, y, -np.inf)[above].mean()
    assert crps_above(case["wrong"]["cry wolf q99"]) < crps_above(case["truth"])
    assert case["s_wrong"]["cry wolf q99"]["twcrps_right_q99"].mean() > case["s_truth"]["twcrps_right_q99"].mean()


class _Known:
    """A wrapper that returns the true conditional quantiles of the synthetic law (or a too-light tail)."""

    def __init__(self, eps, light: bool):
        self.eps, self.light = eps, light

    def fit(self, X, y):
        self._train_range = (float(np.min(y)), float(np.max(y)))
        return self

    def predict_distribution(self, X):
        mu, sg = 2 * X["x0"].to_numpy() + X["x1"].to_numpy() ** 2, np.exp(0.4 * X["x2"].to_numpy())
        Q = _too_light(self.eps, mu, sg) if self.light else mu[:, None] + sg[:, None] * self.eps.ppf(LEVELS)
        return DistributionPrediction.from_multi_quantile(Q, LEVELS, train_range=self._train_range)


def test_redraw_both_sets_per_fold():
    from scoringbench.univariate.tail.runner import benchmark_split

    train, test = benchmark_split(100, 10, 50, 42, 0)
    other_train, other_test = benchmark_split(100, 10, 50, 42, 1)
    assert len(set(train)) == 10 and len(set(test)) == 50
    assert set(train).isdisjoint(test)
    assert set(train) != set(other_train) and set(test) != set(other_test)
    replay_train, replay_test = benchmark_split(100, 10, 50, 42, 1)
    np.testing.assert_array_equal(replay_train, other_train)
    np.testing.assert_array_equal(replay_test, other_test)


def test_pipeline_end_to_end(tmp_path, monkeypatch):
    """run_tail_benchmark on synthetic data: the stored columns, the calibration record, resume."""

    from scoringbench.univariate.tail import runner
    eps = FAMILIES["lognormal"]
    X, y, _, _ = _data(eps, 30_000, 4)
    monkeypatch.setattr(runner, "load_tail_dataset", lambda ds: (X, pd.Series(y)))
    models = {"truth": lambda: _Known(eps, False), "light": lambda: _Known(eps, True)}
    run = lambda: runner.run_tail_benchmark([{"name": "syn"}], models, tmp_path, context_size=1000, n_resamples=2,
                                            n_test=10_000, seed=0)
    run()
    df = {m: pd.read_parquet(tmp_path / "raw" / m / "syn.parquet") for m in models}
    for m, d in df.items():
        assert sorted(d["fold"]) == [0, 1] and ("error" not in d or d["error"].isna().all()), m
        tail = {f"{s}_{side}{u}" for side, us in (("right", ("_q99", "_q99_smooth", "_cond")),
                                                  ("left", ("_q01", "_q01_smooth", "_cond")))
                for s, u in [(r, x) for r in ("twcrps", "twcrts") for x in us if r == "twcrps" or "smooth" not in x]
                + [("fz0", "")]}
        cal = {f"tailcal_{k}_{t}" for k in ("occurrence", "severity") for t in ("right_q99", "left_q01")}
        assert tail | cal | {"crps", "brier_atom", "log_atom", "tweedie_p0", "tweedie_p1.5", "one_minus_gini",
                             "pareto_logs_right", "wscrps_right_q99", "zero_tail_mass_right_q99",
                             "conditional_xi_right", "one_minus_cpa"} <= set(d.columns), m
        assert {c for c in d.columns if c.startswith(("twcrps", "twcrts", "fz0", "tailcal"))} == tail | cal, m
        v = d[sorted(cal)].to_numpy()
        assert (np.isnan(v) | ((v >= 0) & (v <= 1))).all(), m
        assert d[["brier_atom", "log_atom"]].isna().all().all(), m   # continuous targets: no atom
    assert (df["light"]["twcrps_right_q99_smooth"] > df["truth"]["twcrps_right_q99_smooth"]).all()
    run()                                                       # resume: nothing is scored again
    path = tmp_path / "raw" / "truth" / "syn.parquet"
    assert len(pd.read_parquet(path)) == 2
    df["truth"].drop(columns="wscrps_right_q99").to_parquet(path)
    with pytest.raises(ValueError, match="predates wsCRPS"):
        run()
    df["truth"].drop(columns="split_id").to_parquet(path)
    with pytest.raises(ValueError, match="different split protocol"):
        run()

def test_conditional_pareto_logs_tracks_covariates_and_cancels_zero_mass():
    from scoringbench.univariate.tail.metrics import conditional_pareto_logs

    levels = np.geomspace(1., 1e-9, 60)
    shape = np.array([.3, .8])
    edges = np.column_stack((np.zeros((2, 2)), levels ** -shape[:, None]))
    y = np.exp(shape)
    for p in (np.ones(2), np.array([.05, .32])):
        mass = np.column_stack((1 - p, np.zeros(2), -np.diff(levels) * p[:, None]))
        score = conditional_pareto_logs(edges, mass, y, 1.)
        np.testing.assert_allclose(score, np.log(shape) + 1 + shape, atol=1e-5)
        assert conditional_pareto_logs(edges[::-1], mass[::-1], y, 1.).mean() > score.mean()


def test_pareto_logs_respects_ties_and_row_assignment(monkeypatch):
    from scoringbench.univariate.tail import config

    monkeypatch.setattr(config, "BO_K_FRACTIONS", (.5,))
    y = np.array([1., 1., 1., 1., 1.1, 3.])
    edges = np.column_stack((np.ones(6), [2., 2., 2., 2., 1.2, 7.]))
    mass = np.ones((6, 1))

    def score(e):
        state = order_statistics(y)
        for rows in (slice(0, 5), slice(5, 6)):
            accumulate_order_statistics(state, e[rows], mass[rows], y[rows])
        return order_statistic_columns(state)["pareto_logs_right"]

    assert score(edges) < score(edges[[0, 1, 2, 3, 5, 4]])
    assert order_statistics(np.ones(6)) is None
