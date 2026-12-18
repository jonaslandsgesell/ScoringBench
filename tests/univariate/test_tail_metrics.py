"""Tail-track scores: closed forms against quadrature, against the main track, and propriety."""

import numpy as np
import pytest
from scipy import integrate, stats

from scoringbench.univariate.metrics import compute_scoring_rules
from scoringbench.univariate.tail.metrics import (calibration_errors, tail_calibration, tail_scores, twcrps, twcrps_smooth,
                                                  var_es)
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
    tail = tail_scores(dist, y, {"q99": np.full(40, 8.0), "cond": np.full(40, 8.0)}, 1.0, 1.0)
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
    thr = {"q99": np.full(n, 1.5), "cond": rng.normal(size=n)}
    whole = tail_scores(dist, y, thr, 1.0, 0.7)
    parts = [tail_scores(_rows(dist, slice(s, s + 4)), y[s:s + 4],
                         {k: u[s:s + 4] for k, u in thr.items()}, 1.0, 0.7) for s in range(0, n, 4)]
    for k, v in whole.items():
        got = np.concatenate([p[k] for p in parts])
        if k.startswith("crts_alpha_"):          # one mean per call, repeated per row
            got, v = got.mean(), v.mean()
        np.testing.assert_allclose(got, v, rtol=1e-12, err_msg=k)
