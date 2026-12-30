"""Finite-level upper quantile comparison on native forecast grids."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import genpareto
from sklearn.metrics import mean_pinball_loss

from scoringbench.univariate.tail import config
from scoringbench.univariate.tail.quantiles import (
    ANCHORS, TARGETS, compare_quantiles, extrapolate, extrapolated_quantile, quantile_scores,
)
from scoringbench.univariate.tail.runner import _evaluator
from scoringbench.univariate.wrappers import DistributionPrediction


@pytest.mark.parametrize("shape", [-.5, 0., .4])
def test_exact_gpd_with_different_conditional_scales(shape):
    def q(t):
        return np.array([-3., 1.]) + np.array([1., 5.]) * genpareto.ppf(t, shape)
    xi, evt = extrapolate(np.stack([q(t) for t in ANCHORS]))
    assert xi == pytest.approx(shape)
    for t in TARGETS:
        np.testing.assert_allclose(evt[t], q(t))
    np.testing.assert_allclose(extrapolated_quantile(q(.98), q(.99), .01, .999, shape), q(.999))


def test_shape_averages_row_indices_before_extrapolating_all_rows():
    anchors = np.array([[0., 0., 3.], [100., 1., 3.], [200., 3., 3.]])
    xi, evt = extrapolate(anchors)
    assert xi == pytest.approx(.5)
    for tau in TARGETS:
        expected = extrapolated_quantile(anchors[1], anchors[2], .05, tau, .5)
        np.testing.assert_allclose(evt[tau], expected)


def test_quantile_ties_and_loss():
    y = np.array([0., 0., 0., 2.])
    q = np.zeros_like(y)
    d = quantile_scores(y, {.7: q, .95: q, .99: q+3})
    assert d["exceed_strict_right_q0.7"] == .25
    assert d["exceed_inclusive_right_q0.7"] == 1
    assert d["exceed_error_right_q0.7"] == 0
    assert d["exceed_error_right_q0.95"] == pytest.approx(.2)
    assert d["exceed_error_right_q0.99"] == pytest.approx(.01)
    assert d["pinball_right_q0.95"] == pytest.approx(mean_pinball_loss(y, q, alpha=.95))


def test_collapsed_anchors_keep_direct_forecasts():
    d = compare_quantiles(np.ones(5), {t: np.zeros(5) for t in ANCHORS + TARGETS})
    assert np.isnan(d["evt_pinball_right_q0.999"])
    assert not any(key.startswith("evt_exceed_") for key in d)
    assert d["pinball_right_q0.999"] == pytest.approx(.999)
    assert d["evt_flat_share"] == 1


def test_tail_runner_scores_whole_fold_once():
    y = np.arange(1., 101.)
    edges = np.array([0., 50., 100.])
    probs = np.column_stack((np.linspace(.1, .9, len(y)), np.linspace(.9, .1, len(y))))
    pred = DistributionPrediction(probas=probs, bin_edges=edges, bin_midpoints=np.array([25., 75.]),
                                  mean=probs @ [25., 75.], train_range=(0., 100.), is_grid_native=True)
    model = SimpleNamespace(predict_distribution=lambda x: pred)
    thresholds = {k: np.full_like(y, 70. if k.startswith("right") else 30.) for k in config.SCORED_THRESHOLDS}
    def run(chunk):
        evaluate = _evaluator(thresholds, {"right": 1., "left": 101.},
                              {k: 1. for k in config.SMOOTH_THRESHOLDS}, [], .1,
                              {k: 30 for k in thresholds}, chunk)
        return evaluate(model, None, y)[0]
    full, split = run(100), run(23)
    assert full["pinball_right_q0.99"] == pytest.approx(
        mean_pinball_loss(y, 100 - .5/probs[:, 1], alpha=.99))
    assert np.isfinite(full["evt_pinball_right_q0.999"])
    for key in full:
        if key.startswith(("pinball_", "evt_", "exceed_")):
            assert split[key] == pytest.approx(full[key])
