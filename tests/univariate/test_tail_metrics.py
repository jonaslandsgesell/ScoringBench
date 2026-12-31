"""Tail-track scores: closed forms against quadrature, against the main track, and propriety."""

import numpy as np
import pytest
from scipy import integrate, stats

from scoringbench.univariate.metrics import compute_scoring_rules
from scoringbench.univariate.tail.metrics import (atom_scores, brier_curve, calibration_errors, elementary_quantile_scores, cpa, exceedance_brier, excess_crps, gini,
                                                  mean_scores, mixture_hill, orient, main_track_crts, pareto_log_loss,
                                                  survival_log_integral, tail_calibration, tail_scores,
                                                  tweedie_deviance, twcrps, twcrps_smooth, twcrts, var_es)
from scoringbench.univariate.tail.runner import atom_intervals, smooth_sigmas
from scoringbench.univariate.wrappers import DistributionPrediction


def _hist(rng, n_rows=6, n_bins=12, with_atom=True):
    edges = np.sort(rng.normal(size=(n_rows, n_bins + 1)) * 3, axis=1)
    if with_atom:
        edges[:, 5] = edges[:, 4]           # a zero-width bin: an atom
    probas = rng.dirichlet(np.ones(n_bins), size=n_rows)
    return edges, probas


def _cdf_fn(edges_row, probas_row):
    c = np.concatenate([[0.0], np.cumsum(probas_row / probas_row.sum())])

    def F(z):
        k = np.searchsorted(edges_row, z, side="right")
        if k == 0:
            return 0.0
        if k >= len(edges_row):
            return 1.0
        a, b = edges_row[k - 1], edges_row[k]
        return c[k - 1] + (c[k] - c[k - 1]) * (z - a) / (b - a)
    return F


@pytest.mark.parametrize("u_kind", ["inside", "below", "above"])
def test_twcrps_matches_quadrature(u_kind):
    rng = np.random.default_rng(0)
    edges, probas = _hist(rng)
    y = rng.normal(size=len(edges)) * 4
    u = {"inside": np.zeros(len(edges)), "below": edges[:, 0] - 1.0, "above": edges[:, -1] + 0.5}[u_kind]
    got = twcrps(edges, probas, y, u)
    for i in range(len(edges)):
        F = _cdf_fn(edges[i], probas[i])
        hi = max(edges[i, -1], y[i], u[i]) + 1.0
        pts = sorted({*edges[i], y[i], u[i]})
        want = integrate.quad(lambda z: (F(z) - (y[i] <= z)) ** 2, u[i], hi, points=pts, limit=500)[0]
        assert got[i] == pytest.approx(want, abs=1e-7)


@pytest.mark.parametrize("u_kind", ["inside", "below", "above"])
def test_left_twcrps_matches_quadrature(u_kind):
    """The reflected forecast gives the left-tail score: the integral of (F(z) - 1{y <= z})^2 below u."""
    rng = np.random.default_rng(5)
    edges, probas = _hist(rng)
    y = rng.normal(size=len(edges)) * 4
    u = {"inside": np.zeros(len(edges)), "below": edges[:, 0] - 0.5, "above": edges[:, -1] + 1.0}[u_kind]
    got = twcrps(*orient(edges, probas, y, u, "left"))
    for i in range(len(edges)):
        F = _cdf_fn(edges[i], probas[i])
        lo = min(edges[i, 0], y[i], u[i]) - 1.0
        pts = sorted({*edges[i], y[i], u[i]})
        want = integrate.quad(lambda z: (F(z) - (y[i] <= z)) ** 2, lo, u[i], points=pts, limit=500)[0]
        assert got[i] == pytest.approx(want, abs=1e-7)


@pytest.mark.parametrize("u_kind", ["inside", "below", "above"])
def test_twcrts_matches_quadrature(u_kind):
    rng = np.random.default_rng(6)
    edges, probas = _hist(rng)
    y = rng.normal(size=len(edges)) * 4
    u = {"inside": np.zeros(len(edges)), "below": edges[:, 0] - 1.0, "above": edges[:, -1] + 0.5}[u_kind]
    a = 1.01

    def s(p, q):
        return (p ** a + (1 - p) ** a) / a - (q * p ** (a - 1) + (1 - q) * (1 - p) ** (a - 1)) / (a - 1) \
            - (1 / a - 1 / (a - 1))
    got = twcrts(edges, probas, y, u, a)
    for i in range(len(edges)):
        F = _cdf_fn(edges[i], probas[i])
        hi = max(edges[i, -1], y[i], u[i]) + 1.0
        pts = sorted({*edges[i], y[i], u[i]})
        want = integrate.quad(lambda z: s(F(z), float(y[i] <= z)), u[i], hi, points=pts, limit=500)[0]
        assert got[i] == pytest.approx(want, abs=1e-7)


def test_twcrts_special_cases():
    """α = 2 is the twCRPS; u = -inf is the main track's crts_alpha_1.01."""
    rng = np.random.default_rng(7)
    edges, probas = _hist(rng)
    y, u = rng.normal(size=len(edges)) * 4, np.zeros(len(edges))
    np.testing.assert_allclose(twcrts(edges, probas, y, u, 2.0), twcrps(edges, probas, y, u), atol=1e-12)
    q = np.sort(rng.normal(size=(40, 19)) * 2 + 5, axis=1)
    nat = DistributionPrediction.from_multi_quantile(q, np.linspace(0.05, 0.95, 19), train_range=(0.0, 10.0)).native
    yy = rng.normal(size=40) * 3 + 5
    assert twcrts(nat.bin_edges, nat.probas, yy, -np.inf, 1.01).mean() == pytest.approx(
        main_track_crts(nat, yy)["crts_alpha_1.01"][0], rel=1e-10)


def _zi_forecast(shrink):
    """Atom at 0 with mass 0.9, then lognormal(0, 1.5) claims as quantile bins; above the claim level 0.9
    (the overall q99) the quantiles are pulled toward q90 by ``shrink`` (1 = the true forecast)."""
    lev = np.r_[np.linspace(0, 0.99, 100), 1 - np.logspace(-2.3, -6, 40)]
    q = np.exp(1.5 * stats.norm.ppf(np.clip(lev, 1e-12, None)))
    q[0] = 0.0
    q90 = np.exp(1.5 * stats.norm.ppf(0.9))
    q = np.where(lev > 0.9, q90 + shrink * (q - q90), q)
    edges = np.r_[0.0, q][None, :]
    probas = np.r_[0.9, 0.1 * np.diff(lev)][None, :]
    return edges, probas / probas.sum()


@pytest.mark.parametrize("score", ["twcrps", "twcrts"])
def test_zero_inflated_truth_wins_above_q99(score):
    """Expected score under the truth, by stratified quantiles of the true forecast: a forecast with a too-light
    claim tail scores worse above the q99, and the whole gap lies there, where the two CDFs differ."""
    t_edges, t_probas = _zi_forecast(1.0)
    w_edges, w_probas = _zi_forecast(0.5)
    c = np.r_[0.0, np.cumsum(t_probas[0])]
    y = np.interp((np.arange(200_000) + 0.5) / 200_000, c, t_edges[0])
    assert (y == 0).mean() == pytest.approx(0.9, abs=1e-4)
    q99 = np.exp(1.5 * stats.norm.ppf(0.9))

    def expected(edges, probas, u):
        e, p = np.repeat(edges, len(y), 0), np.repeat(probas, len(y), 0)
        if score == "twcrps":
            return twcrps(e, p, y, np.full(len(y), u)).mean()
        return twcrts(e, p, y, np.full(len(y), u), 1.01).mean()
    assert expected(w_edges, w_probas, q99) > expected(t_edges, t_probas, q99)
    full_gap = expected(w_edges, w_probas, -np.inf) - expected(t_edges, t_probas, -np.inf)
    tail_gap = expected(w_edges, w_probas, q99) - expected(t_edges, t_probas, q99)
    assert full_gap == pytest.approx(tail_gap, rel=1e-6)


def test_left_var_es_uniform():
    """On the reflected forecast, VaR and ES at 0.99 are minus the 0.01-quantile and minus the mean below it."""
    e, p, _, _ = orient(np.array([[0.0, 10.0]]), np.array([[1.0]]), np.zeros(1), 0.0, "left")
    var, es = var_es(e, p, 0.99)
    assert var[0] == pytest.approx(-0.1)
    assert es[0] == pytest.approx(-0.05)


def test_atom_scores():
    """Classes: y in [-0.5, 0.5], y in [0.5, 1.5], elsewhere. The forecast has an atom of 0.4 at 1 and spreads the
    rest uniformly on [0, 2]: P = (0.15, 0.15 + 0.4 + 0.15, 0.15)."""
    edges = np.array([0.0, 1.0, 1.0, 2.0])
    probas = np.tile([0.3, 0.4, 0.3], (3, 1))
    y = np.array([0.2, 1.0, 1.8])
    got = atom_scores(edges, probas, y, [(-0.5, 0.5), (0.5, 1.5)])
    P = np.array([0.15, 0.7, 0.15])
    want = [((P - np.eye(3)[k]) ** 2).sum() for k in range(3)]
    np.testing.assert_allclose(got["brier_atom"], want)
    np.testing.assert_allclose(got["log_atom"], -np.log(P))
    assert np.isnan(atom_scores(edges, probas, y, [])["log_atom"]).all()


def test_atom_intervals_and_smooth_sigmas():
    zi = np.r_[np.zeros(90), np.arange(1.0, 11.0)]
    assert atom_intervals(zi) == [(-0.5, 0.5)]
    assert atom_intervals(np.arange(100.0)) == []
    inner = np.r_[np.full(10, 5.0), np.linspace(0, 4.6, 45), np.linspace(5.2, 9, 45)]
    assert atom_intervals(inner) == [pytest.approx((4.9, 5.1))]   # half the gap to 5.2, the nearer neighbour
    assert smooth_sigmas(zi)["left_q01"] == 0           # the left smooth score is NaN on an atom


@pytest.mark.parametrize("sigma", [0.3, 2.0])
def test_twcrps_smooth_matches_quadrature(sigma):
    rng = np.random.default_rng(4)
    edges, probas = _hist(rng)
    y = rng.normal(size=len(edges)) * 5          # some rows fall outside the grid
    u = rng.normal(size=len(edges))
    got = twcrps_smooth(edges, probas, y, u, sigma)
    for i in range(len(edges)):
        F = _cdf_fn(edges[i], probas[i])
        lo, hi = min(edges[i, 0], y[i]) - 1.0, max(edges[i, -1], y[i]) + 1.0
        pts = sorted({*edges[i], y[i], u[i]})
        f = lambda z: (F(z) - (y[i] <= z)) ** 2 * stats.norm.cdf((z - u[i]) / sigma)
        want = integrate.quad(f, lo, hi, points=pts, limit=500)[0]
        assert got[i] == pytest.approx(want, abs=1e-7)


@pytest.mark.parametrize("offset, width", [(1e3, 1e-5), (1e6, 1e-7), (0.5, 1e-4)])
def test_twcrps_smooth_with_narrow_bins(offset, width):
    """Many narrow, steep bins, far above u (weight 1: equals twCRPS) or near u (against quadrature)."""
    rng = np.random.default_rng(6)
    edges = offset + np.cumsum(np.r_[0, rng.uniform(0.5, 1.5, 200) * width])
    probas = rng.dirichlet(np.ones(200), size=3)
    y = offset + rng.uniform(0, 200 * width, 3)
    got = twcrps_smooth(np.broadcast_to(edges, (3, 201)), probas, y, np.zeros(3), 1.0)
    if offset > 100:
        want = twcrps(np.broadcast_to(edges, (3, 201)), probas, y, np.zeros(3))
    else:
        want = []
        for i in range(3):
            F = _cdf_fn(edges, probas[i])
            f = lambda z: (F(z) - (y[i] <= z)) ** 2 * stats.norm.cdf(z)
            knots = np.unique(np.r_[edges, y[i]])
            want.append(sum(integrate.quad(f, lo, hi)[0] for lo, hi in zip(knots[:-1], knots[1:])))
    np.testing.assert_allclose(got, want, rtol=1e-9)


def test_twcrps_smooth_tends_to_the_indicator_weight():
    rng = np.random.default_rng(5)
    edges, probas = _hist(rng, with_atom=False)
    y, u = rng.normal(size=len(edges)) * 3, rng.normal(size=len(edges))
    np.testing.assert_allclose(twcrps_smooth(edges, probas, y, u, 1e-7), twcrps(edges, probas, y, u), atol=1e-6)


def test_tail_calibration():
    """Uniform on [0, 10], u = 8: P(Y > u) = 0.2 and the excess PIT of y = 9 is 0.5."""
    edges, probas = np.array([0.0, 10.0]), np.array([[1.0]] * 3)
    sf, pit = tail_calibration(edges, probas, np.array([5.0, 9.0, 12.0]), np.full(3, 8.0))
    np.testing.assert_allclose(sf, 0.2)
    assert np.isnan(pit[0]) and pit[1] == pytest.approx(0.5) and pit[2] == 1.0
    sf, pit = tail_calibration(edges, probas[:1], np.array([12.0]), np.array([11.0]))   # no mass above u
    assert sf[0] == 0.0 and pit[0] == 1.0


def test_calibration_errors():
    occ, ks = calibration_errors(30, 30.0, np.linspace(0.01, 0.99, 30))
    assert occ == 0.0 and ks < 0.05
    assert calibration_errors(5, 0.0, [1.0] * 5) == (1.0, 1.0)          # no predicted mass above u
    assert calibration_errors(40, 10.0, [0.5])[0] == pytest.approx(np.tanh(np.log(4) / 2))
    assert np.isnan(calibration_errors(0, 3.0, [])[1])


def test_crps_agrees_with_main_track():
    rng = np.random.default_rng(1)
    q = np.sort(rng.normal(size=(40, 19)) * 2 + 5, axis=1)
    alphas = np.linspace(0.05, 0.95, 19)
    dist = DistributionPrediction.from_multi_quantile(q, alphas, train_range=(0.0, 10.0))
    y = rng.normal(size=40) * 3 + 5
    main = compute_scoring_rules(dist, y)
    nat = dist.native
    assert twcrps(nat.bin_edges, nat.probas, y, -np.inf).mean() == pytest.approx(main["crps"], rel=1e-9)
    tail = tail_scores(dist, y, {"right_q99": np.full(40, 8.0)}, {"right": 1.0}, {"right_q99": 1.0}, [])
    assert [k for k in tail if k.startswith("crts_")] == ["crts_alpha_1.01"]
    assert tail["crts_alpha_1.01"].mean() == pytest.approx(main["crts_alpha_1.01"], rel=1e-9)


def test_var_es_uniform():
    edges, probas = np.array([[0.0, 10.0]]), np.array([[1.0]])
    var, es = var_es(edges, probas, 0.9)
    assert var[0] == pytest.approx(9.0)
    assert es[0] == pytest.approx(9.5)


def test_twcrps_ignores_the_shape_below_u():
    """Two forecasts with the same F(u) and the same law above u get the same twCRPS."""
    edges = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    a, b = np.array([[0.1, 0.5, 0.3, 0.1]]), np.array([[0.4, 0.2, 0.3, 0.1]])
    y, u = np.array([0.5, 1.5, 3.5]), np.full(3, 2.0)
    a, b = np.repeat(a, 3, axis=0), np.repeat(b, 3, axis=0)
    np.testing.assert_allclose(twcrps(edges, a, y, u), twcrps(edges, b, y, u))


@pytest.mark.parametrize("head", ["quantile", "histogram"])
def test_scoring_row_slices_equals_scoring_all_rows(head):
    from scoringbench.univariate.tail.metrics import tail_scores
    from scoringbench.univariate.tail.runner import _rows

    rng = np.random.default_rng(3)
    n = 9
    if head == "quantile":
        alphas = np.linspace(0.05, 0.95, 19)
        q = np.sort(rng.standard_t(3, size=(n, alphas.size)) * 2 + rng.normal(size=(n, 1)), axis=1)
        dist = DistributionPrediction.from_multi_quantile(q, alphas, train_range=(-4.0, 4.0))
    else:
        edges = np.linspace(-6, 6, 31)      # one grid shared by all rows, as TabPFN gives
        dist = DistributionPrediction.from_histogram(edges, rng.dirichlet(np.ones(30), size=n),
                                                     train_range=(-4.0, 4.0), is_grid_native=True)
    y = rng.standard_t(3, size=n) * 2
    thr = {"right_q99": np.full(n, 1.5), "right_cond": rng.normal(size=n),
           "left_q01": np.full(n, -1.5), "left_cond": rng.normal(size=n)}
    args = ({"right": 1.0, "left": 1.0}, {"right_q99": 0.7, "left_q01": 0.7}, [(-1.5, -0.5), (0.5, 1.0)])
    whole = tail_scores(dist, y, thr, *args)
    parts = [tail_scores(_rows(dist, slice(s, s + 4)), y[s:s + 4],
                         {k: u[s:s + 4] for k, u in thr.items()}, *args) for s in range(0, n, 4)]
    for k, v in whole.items():
        got = np.concatenate([p[k] for p in parts])
        if k.startswith("crts_alpha_"):          # one mean per call, repeated per row
            got, v = got.mean(), v.mean()
        np.testing.assert_allclose(got, v, rtol=1e-12, err_msg=k)


@pytest.mark.parametrize("p", [0.0, 1.2, 1.5, 1.8])
def test_tweedie_matches_sklearn(p):
    from sklearn.metrics import mean_tweedie_deviance
    rng = np.random.default_rng(0)
    y = rng.gamma(0.5, 2.0, 500) * (rng.random(500) < 0.3)      # zero-inflated
    mu = rng.gamma(2.0, 0.5, 500)
    assert tweedie_deviance(y, mu, p).mean() == pytest.approx(mean_tweedie_deviance(y, mu, power=p), rel=1e-10)


def test_tweedie_mean_is_optimal():
    rng = np.random.default_rng(1)
    y = rng.gamma(0.3, 3.0, 20_000) * (rng.random(20_000) < 0.2)
    for p in (1.2, 1.5, 1.8):
        loss = [tweedie_deviance(y, np.full_like(y, m), p).mean() for m in y.mean() * np.array([0.9, 1.0, 1.1])]
        assert loss[1] < loss[0] and loss[1] < loss[2]


def _ties(rng, n):
    return rng.integers(0, 6, n).astype(float), rng.integers(0, 4, n).astype(float)


def test_cpa_binary_is_auc():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(2)
    y = (rng.random(300) < 0.3).astype(float)
    mu = np.round(y + rng.normal(size=300), 1)                  # many ties in the predictor
    assert cpa(y, mu) == pytest.approx(roc_auc_score(y, mu), abs=1e-12)


def test_cpa_without_ties_is_spearman():
    rng = np.random.default_rng(3)
    y = rng.normal(size=400)
    mu = y + rng.normal(size=400)
    assert cpa(y, mu) == pytest.approx((stats.spearmanr(y, mu).statistic + 1) / 2, abs=1e-12)


def test_cpa_matches_pairwise_form():
    """Gneiting & Walz (2022), Theorem 1: pairs weighted by their class distance, predictor ties count 1/2."""
    rng = np.random.default_rng(4)
    y, mu = _ties(rng, 60)
    cls = stats.rankdata(y, method="dense")
    d = cls[None, :] - cls[:, None]                             # j - i for the pair (row i, row j)
    s = (mu[:, None] < mu[None, :]) + 0.5 * (mu[:, None] == mu[None, :])
    assert cpa(y, mu) == pytest.approx((d * s)[d > 0].sum() / d[d > 0].sum(), abs=1e-12)


@pytest.mark.parametrize("r,expected", [(0.8, 0.893), (0.5, 0.741), (0.2, 0.596)])
def test_cpa_gaussian_table_1(r, expected):
    """Gneiting & Walz (2022), Table 1: CPA = (1/2)(rho_S + 1), rho_S = (6/pi) arcsin(r/2)."""
    rng = np.random.default_rng(5)
    y = rng.normal(size=400_000)
    mu = r * y + np.sqrt(1 - r ** 2) * rng.normal(size=400_000)
    assert cpa(y, mu) == pytest.approx(expected, abs=2e-3)


def test_gini_binary_is_twice_auc_minus_one():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(6)
    y = (rng.random(300) < 0.2).astype(float)
    mu = np.round(y + rng.normal(size=300), 1)
    assert gini(y, mu) == pytest.approx(2 * roc_auc_score(y, mu) - 1, abs=1e-12)


def test_gini_is_rank_covariance():
    """The mid-solution for ties (Brauer & Wuthrich 2025, eq. 3.11) gives mid-ranks of the predictor."""
    rng = np.random.default_rng(7)
    y, mu = _ties(rng, 200)
    ref = np.cov(y, stats.rankdata(mu))[0, 1] / np.cov(y, stats.rankdata(y))[0, 1]
    assert gini(y, mu) == pytest.approx(ref, abs=1e-12)


def test_gini_and_cpa_are_rank_diagnostics():
    rng = np.random.default_rng(8)
    y = rng.gamma(0.5, 2.0, 500) * (rng.random(500) < 0.3)
    mu = y + rng.gamma(1.0, 1.0, 500)
    assert gini(y, y) == pytest.approx(1.0) and cpa(y, y) == pytest.approx(1.0)
    assert gini(y, np.ones_like(y)) == pytest.approx(0.0) and cpa(y, np.ones_like(y)) == pytest.approx(0.5)
    assert gini(y, 5 * mu ** 2) == pytest.approx(gini(y, mu)) and cpa(y, np.log(mu)) == pytest.approx(cpa(y, mu))


def test_mean_scores_negative_targets():
    y = np.array([-1.0, 0.0, 2.0, 3.0])
    out = mean_scores(y, np.array([0.0, 0.5, 1.5, 2.0]), mu_floor=1e-3)
    assert np.isnan(out["tweedie_p1.5"]) and np.isnan(out["one_minus_gini"])
    assert np.isfinite(out["tweedie_p0"]) and np.isfinite(out["one_minus_cpa"])


def _pareto_sf_fn(edges_row, probas_row):
    """S of the histogram with Pareto pieces between positive edges where S > 0 at both ends, linear elsewhere."""
    d = 1 - np.concatenate([[0.0], np.cumsum(probas_row / probas_row.sum())])
    d[-1] = 0.0

    def S(z):
        k = np.searchsorted(edges_row, z, side="right")
        if k == 0:
            return 1.0
        if k >= len(edges_row):
            return 0.0
        a, b, sa, sb = edges_row[k - 1], edges_row[k], d[k - 1], d[k]
        if a > 0 and b > a and sa > sb > 0:
            return sa * (z / a) ** (-np.log(sa / sb) / np.log(b / a))
        return sa + (sb - sa) * (z - a) / (b - a)
    return S


def test_survival_log_integral_matches_quadrature():
    rng = np.random.default_rng(11)
    edges, probas = _hist(rng)
    edges = edges + 6.0                      # most of the mass above 0, some edges below
    z = np.array([0.05, 1.0, 3.0, 6.0, 9.0, 40.0])
    S, I = survival_log_integral(edges, probas, z)
    for i in range(len(edges)):
        Sf = _pareto_sf_fn(edges[i], probas[i])
        for j, zz in enumerate(z):
            assert S[i, j] == pytest.approx(Sf(zz), abs=1e-12)
            hi = max(edges[i, -1], zz) + 1.0
            pts = sorted({zz, *edges[i][edges[i] > zz]})
            want = integrate.quad(lambda x: Sf(x) / x, zz, hi, points=pts, limit=500)[0]
            assert I[i, j] == pytest.approx(want, abs=1e-8)


def test_excess_crps_matches_quadrature():
    rng = np.random.default_rng(12)
    edges, probas = _hist(rng)
    edges = edges + 6.0
    for t in (2.0, 6.0, edges.max() + 1.0):  # the last threshold lies above every forecast's support
        y = t + rng.exponential(3.0, size=len(edges))
        got = excess_crps(edges, probas, y, t)
        for i in range(len(edges)):
            Sf = _pareto_sf_fn(edges[i], probas[i])
            St = Sf(t)
            if St <= 0:
                assert got[i] == pytest.approx((y[i] - t) / t)
                continue
            G = lambda z: 1 - Sf(z) / St
            hi = max(edges[i, -1], y[i]) + 1.0
            pts = sorted({y[i], *edges[i][edges[i] > t]})
            want = integrate.quad(lambda z: (G(z) - (y[i] <= z)) ** 2, t, hi, points=pts, limit=500)[0] / t
            assert got[i] == pytest.approx(want, abs=1e-8)


def test_only_the_brier_term_sees_the_exceedance_probability():
    """Holzmann & Klar (2017): the outcome-weighted CRPS ignores P(Y > t); the Brier term of their eq. (12) does not."""
    edges = np.broadcast_to(np.array([0.5, 1.0, 2.0, 4.0, 8.0, 16.0]), (2, 6))
    p = np.array([0.5, 0.3, 0.1, 0.07, 0.03])
    heavier = np.r_[p[:2] * 0.8, p[2:] * (1 + 0.8 * p[:2].sum() * 0.25 / p[2:].sum())]   # same shape above t = 2
    probas = np.stack([p, heavier / heavier.sum()])
    y, t = np.array([3.0, 3.0]), 2.0
    crps = excess_crps(edges, probas, y, t)
    assert crps[0] == pytest.approx(crps[1], rel=1e-12)
    brier = exceedance_brier(edges, probas, np.array([3.0, 3.0]), t)
    assert brier == pytest.approx((1 - probas[:, 2:].sum(axis=1)) ** 2)
    assert brier[0] != pytest.approx(brier[1])


def test_pareto_log_loss_is_minimised_at_the_hill_estimate():
    gammas = np.linspace(0.1, 2.0, 400)
    losses = [pareto_log_loss(g, 0.6) for g in gammas]
    assert gammas[int(np.argmin(losses))] == pytest.approx(0.6, abs=0.01)


@pytest.mark.parametrize("gamma", [0.3, 0.7, 1.2])
def test_mixture_hill_of_a_pareto_forecast_is_its_index(gamma):
    """For a Pareto(γ) forecast the Hill functional is γ at every level; here on a fine piecewise-linear grid."""
    levels = np.r_[0.0, 1 - np.geomspace(1.0, 1e-7, 3000)[1:]]
    q = stats.genpareto(c=gamma, scale=gamma).ppf(levels) + 1.0      # Pareto(γ) on [1, ∞)
    edges, probas = q[None, :], np.diff(levels)[None, :]
    z = np.geomspace(1.0, 1e6, 2000)
    S, I = survival_log_integral(edges, probas, z)
    for p in (1e-2, 1e-3):
        assert mixture_hill(z, S[0], I[0], p) == pytest.approx(gamma, rel=0.02)


def test_elementary_quantile_scores_integrate_to_the_pinball_loss():
    rng = np.random.default_rng(5)
    q, y, tau = rng.normal(size=50) * 3, rng.normal(size=50) * 3, 0.99
    theta = np.linspace(-15, 15, 300_001)
    got = elementary_quantile_scores(q, y, theta, tau).sum(axis=1) * (theta[1] - theta[0])
    np.testing.assert_allclose(got, ((y < q) - tau) * (q - y), atol=1e-3)


def test_brier_curve_integrates_to_the_twcrps():
    rng = np.random.default_rng(6)
    edges, probas = _hist(rng)
    y, u = rng.normal(size=len(edges)) * 4, 0.5
    z = np.linspace(u, max(edges.max(), y.max()) + 1.0, 200_001)
    got = brier_curve(edges, probas, y, z).sum(axis=1) * (z[1] - z[0])
    np.testing.assert_allclose(got, twcrps(edges, probas, y, np.full(len(y), u)), atol=1e-3)


def test_mean_index_averages_rowwise_after_rearrangement():
    from scoringbench.univariate.tail.conditional import mean_index

    q = np.array([[0., 0.], [1., 30.], [2., 10.]])
    assert mean_index(q) == pytest.approx(.5)
    q[2, 1] = 30.
    with pytest.raises(ValueError, match="Nonpositive"):
        mean_index(q)


def test_direct_quantiles_use_validation_for_stopping_and_hold_out_test_targets():
    import pandas as pd
    from scoringbench.univariate.tail import conditional as c

    rng = np.random.default_rng(42)
    x = pd.DataFrame({"x": rng.normal(size=3000)})
    y = pd.Series(rng.exponential(size=len(x)))
    train, valid, test = c.split_rows(len(y))
    assert [len(train), len(valid), len(test)] == [2400, 300, 300]
    np.testing.assert_array_equal(np.sort(np.r_[train, valid, test]), np.arange(len(y)))
    baseline = next(c.refits(x, y, index=2, draws=[0]))
    y.iloc[test] = 0
    assert next(c.refits(x, y, index=2, draws=[0])) == baseline
    X, target, _ = c.prepare(x, y)
    q = np.stack(list(c.quantiles(X, target, train, valid, test, c.LEVELS)))
    assert q.shape == (3, len(test))
    assert baseline["xi"] == pytest.approx(c.mean_index(q))
    expected = c.HistGradientBoostingRegressor(
        loss="quantile", quantile=.995, random_state=0, early_stopping=True
    ).fit(X[train], target[train], X_val=X[valid], y_val=target[valid])
    np.testing.assert_allclose(q[1], expected.predict(X[test]))


def test_direct_hurdle_estimate_ignores_test_targets():
    import pandas as pd
    from scoringbench.univariate.tail import conditional as c

    rng = np.random.default_rng(42)
    x = pd.DataFrame({"x": rng.normal(size=5000)})
    y = pd.Series(rng.exponential(size=len(x)) * rng.binomial(1, .2, size=len(x)))
    train, _, test = c.split_rows(len(y))
    result = next(c.refits(x, y, index=3, draws=[0]))
    assert np.isfinite(result["xi"])
    assert result["positive_fit"] == (y.iloc[train] > 0).sum()
    assert result["eligible"] == len(test)
    y.iloc[test] = -1
    assert next(c.refits(x, y, index=3, draws=[0])) == result


def test_hurdle_levels_and_zero_spacings():
    from scoringbench.univariate.tail.conditional import severity_levels, TAIL_PROBS

    levels = severity_levels(np.array([0., .005, .01, .5]), TAIL_PROBS)
    np.testing.assert_allclose(levels[:, -1], [.98, .99, .995])
    np.testing.assert_allclose(levels[:, 2], [0., .5, .75])
    np.testing.assert_array_equal(levels[1] > 0, [False, False, True, True])


def test_hurdle_screen_refits_on_all_rows(monkeypatch):
    from scoringbench.univariate.tail import conditional as c

    parts = c.split_rows(150)
    y = np.arange(150) % 2
    monkeypatch.setattr(c, "prepare", lambda X, target: (X, target, parts))
    counts = []

    def estimate(X, target, train, valid, test, seed):
        for rows, source in zip((train, valid, test), parts):
            assert len(rows) == len(source) and np.isin(rows, source).all()
        counts.append(target[train].sum())
        return len(counts), len(test), int(target[train].sum()), 0, 0

    monkeypatch.setattr(c, "hurdle_estimate", estimate)
    result = c.screen(None, y, index=5)
    assert len(counts) == 200 and min(counts) < y[parts[0]].sum() < max(counts)
    assert (result["xi"], result["lower"], result["upper"]) == (1, 11, 191)

def test_hurdle_cutoff_counts_exact_zeros_only():
    from scoringbench.univariate.tail.conditional import uses_hurdle

    assert uses_hurdle([-1, 0] + [1] * 98)
    assert not uses_hurdle([-1, 0] + [1] * 99)
    assert not uses_hurdle([-1] * 40 + [1] * 60)
