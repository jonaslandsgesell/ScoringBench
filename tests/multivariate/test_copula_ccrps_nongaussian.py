"""Non-Gaussian validity tests of the sample-based copula cCRPS.

The estimator (``conditional_uniform_draws`` + ``weighted_fair_crps``, m = 600 draws
as in the benchmark) is compared with ground truth that never uses the
conditional-sampling or likelihood-weighting code, on tail-dependent copulas and
heavy-tailed / skewed / bimodal marginals:

* Student-t copula (nu = 3, strong mixed-sign correlations up to 0.9), d = 4: the
  conditional of a multivariate t is again t, so ``Y_k | Y_S`` is known in closed
  form (scipy only).  The vine is the exact t-vine (t pair copulas with df
  nu + tree level), checked against the t-copula density.
* Mixed-family vine (rotated Clayton, BB1, Gumbel), d = 3, every order: the
  conditional is obtained by integrating the vine's joint density on a
  normal-score grid, which uses only ``Vinecop.pdf``.
* Extreme but plausible conditioning values (a strongly dependent pair in the
  same 0.1% tail).

Each case must agree within 4 Monte-Carlo standard errors plus a small allowance
(self-normalisation bias, grid error of the reference), and the per-case z-scores
must look like N(0, 1) noise overall.

Conflicting conditioning values (``test_conflicting_conditioning_needs_and_gets_ess_top_up``):
when the conditioning values are very unlikely under the copula (a pair with
correlation 0.9 in opposite tails) and the ordering needs likelihood weighting,
the weights degenerate and a fixed m = 600 is biased low.  The test checks that
this happens without top-up and that the wrapper's adaptive ESS top-up removes it.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

pv = pytest.importorskip("pyvinecopulib")
from scipy import stats  # noqa: E402
from scipy.special import ndtr, ndtri  # noqa: E402

from scoringbench.multivariate.wrappers.copula_ccrps import (  # noqa: E402
    PIT_CLIP,
    conditional_crps_term,
    conditional_uniform_draws,
    effective_sample_size,
    is_admissible,
    weighted_fair_crps,
)

M_DRAWS = 600   # as in the benchmark

# ---------------------------------------------------------------------------
# Non-Gaussian marginal quantile functions
# ---------------------------------------------------------------------------
MARGINALS = {
    "t3": lambda u: stats.t.ppf(u, 3),                                         # heavy tails
    "sinh-arcsinh": lambda u: np.sinh((np.arcsinh(ndtri(u)) + 0.6) / 0.6),     # skewed + heavy
    "bimodal": lambda u: ndtri(u) + 3.0 * np.tanh(4.0 * ndtri(u)),             # two modes
    "lognormal": lambda u: np.exp(ndtri(u)),                                   # skewed
}

# ---------------------------------------------------------------------------
# CRPS of the reference distributions, and test helpers
# ---------------------------------------------------------------------------
_S = np.linspace(-8.5, 8.5, 4001)
_P, _DP = ndtr(_S), stats.norm.pdf(_S) * (_S[1] - _S[0])


def crps_from_quantiles(Q, y):
    """CRPS = 2 int_0^1 (1{y < Q(p)} - p)(Q(p) - y) dp, with Q on the grid ``_P``."""
    y = y[:, None]
    return (2.0 * ((y < Q).astype(float) - _P[None, :]) * (Q - y) * _DP[None, :]).sum(1)


def crps_discrete(x, p, y):
    """Exact CRPS of the discrete law with support ``x`` and masses ``p`` (rows)."""
    o = np.argsort(x, 1)
    xs, ps = np.take_along_axis(x, o, 1), np.take_along_axis(p, o, 1)
    ps = ps / ps.sum(1, keepdims=True)
    c = np.cumsum(ps, 1)
    return (ps * np.abs(xs - y[:, None])).sum(1) - (ps * xs * ((c - ps) - (1.0 - c))).sum(1)


def estimate(vc, S, k, U_S, y, qf, m, seed):
    draws, w, weighted = conditional_uniform_draws(vc, S, k, U_S, m, np.random.default_rng(seed))
    return weighted_fair_crps(qf(draws), w, y), w, weighted


def z_scores(est, truth, allowance):
    """(z beyond the relative allowance, raw z) of the mean difference."""
    diff = est - truth
    se = diff.std(ddof=1) / math.sqrt(len(diff))
    excess = max(abs(diff.mean()) - allowance * abs(truth.mean()), 0.0)
    return math.copysign(excess / se, diff.mean()), diff.mean() / se


def check_cases(results, label):
    """Every case within 4 SE (+ allowance); raw z-scores look like N(0, 1) noise."""
    worst = max(results, key=lambda r: abs(r[1]))
    assert abs(worst[1]) < 4.0, f"{label}: {worst[0]} off by {worst[1]:.1f} SE beyond allowance"
    raw = np.array([r[2] for r in results])
    assert abs(raw.mean()) < 4.0 / math.sqrt(len(raw)) + 0.3, f"{label}: systematic bias, mean z {raw.mean():.2f}"
    assert raw.std() < 1.6, f"{label}: z spread {raw.std():.2f} (errors larger than the MC error)"


# ---------------------------------------------------------------------------
# Student-t copula: exact conditionals
# ---------------------------------------------------------------------------
NU = 3.0


def _partial_corr(R, a, b, cond):
    idx = [a, b] + list(cond)
    P = np.linalg.inv(R[np.ix_(idx, idx)])
    return -P[0, 1] / math.sqrt(P[0, 0] * P[1, 1])


@pytest.fixture(scope="module")
def t_model():
    d = 4
    A = np.random.default_rng(11).normal(size=(d, d)) + 1.5
    C = A @ A.T
    R = C / np.sqrt(np.outer(np.diag(C), np.diag(C)))
    D = np.diag([1.0, 1.0, -1.0, 1.0])
    R = D @ R @ D                                   # mixed-sign, strong dependence
    structure = pv.RVineStructure.sample(d, seeds=[7])
    Mx = np.asarray(structure.matrix)
    pcs = [[pv.Bicop(family=pv.BicopFamily.student,
                     parameters=np.array([[_partial_corr(R, Mx[d - 1 - e, e] - 1, Mx[t, e] - 1,
                                                         [Mx[j, e] - 1 for j in range(t)])],
                                          [NU + t]]))
            for e in range(d - 1 - t)] for t in range(d - 1)]
    vc = pv.Vinecop.from_structure(structure=structure, pair_copulas=pcs)
    u = np.random.default_rng(0).uniform(0.01, 0.99, size=(300, d))
    x = stats.t.ppf(u, NU)
    ref = stats.multivariate_t(np.zeros(d), R, df=NU).pdf(x) / np.prod(stats.t.pdf(x, NU), 1)
    assert np.max(np.abs(vc.pdf(u) / ref - 1)) < 1e-6, "t-vine != t copula"
    names = ["t3", "sinh-arcsinh", "bimodal", "lognormal"]
    return R, vc, {j: MARGINALS[names[j]] for j in range(d)}


def _t_conditional(R, S, k, U_S):
    """Location, scale and df of T_nu^{-1}(U_k) | U_S under the t copula."""
    x = stats.t.ppf(np.clip(U_S, PIT_CLIP, 1 - PIT_CLIP), NU)
    Sss, Sks = R[np.ix_(S, S)], R[k, S]
    B = np.linalg.solve(Sss, Sks)
    q = np.einsum("ij,ij->i", x @ np.linalg.inv(Sss), x)
    scale = np.sqrt((R[k, k] - Sks @ B) * (NU + q) / (NU + len(S)))
    return x @ B, scale, NU + len(S)


def t_truth(R, S, k, U_S, y, qf):
    loc, scale, df = _t_conditional(R, S, k, U_S)
    z = loc[:, None] + scale[:, None] * stats.t.ppf(_P, df)[None, :]
    return crps_from_quantiles(qf(np.clip(stats.t.cdf(z, NU), 1e-15, 1 - 1e-15)), y)


def t_sample_y(R, S, k, U_S, qf, rng):
    """Scoring points drawn from the true conditional."""
    loc, scale, df = _t_conditional(R, S, k, U_S)
    z = loc + scale * stats.t.ppf(rng.uniform(size=len(loc)), df)
    return qf(np.clip(stats.t.cdf(z, NU), 1e-15, 1 - 1e-15))


def test_t_copula_orders(t_model):
    R, vc, qfs = t_model
    d, n = R.shape[0], 80
    U = vc.sample(n, seeds=[3])
    Y = np.column_stack([qfs[j](U[:, j]) for j in range(d)])
    orders = list(itertools.permutations(range(d)))
    orders = [orders[i] for i in np.random.default_rng(0).choice(len(orders), 6, replace=False)]
    results, n_weighted = [], 0
    for oi, order in enumerate(orders):
        for pos in range(1, d):
            S, k = list(order[:pos]), order[pos]
            est, _, weighted = estimate(vc, S, k, U[:, S], Y[:, k], qfs[k], M_DRAWS, seed=100 * oi + pos)
            truth = t_truth(R, S, k, U[:, S], Y[:, k], qfs[k])
            results.append(((order, pos), *z_scores(est, truth, allowance=2e-3)))
            n_weighted += weighted
    assert 0 < n_weighted < len(results), "both exact and weighted paths must be exercised"
    check_cases(results, "t copula d=4")


# ---------------------------------------------------------------------------
# Mixed-family vine: conditionals by integrating the joint density
# ---------------------------------------------------------------------------

def _grid_truth(vc, S, k, U_S, y, qf, nk=300, nw=120, zmax=7.5):
    """CRPS of Y_k | U_S by integrating ``vc.pdf`` over the free variable on a z-grid."""
    d = vc.dim
    W = [j for j in range(d) if j not in S and j != k]
    zk = np.linspace(-zmax, zmax, nk)
    zw = np.linspace(-zmax, zmax, nw) if W else np.zeros(1)
    gk, gw = (g.ravel() for g in np.meshgrid(zk, zw, indexing="ij"))
    jac = stats.norm.pdf(gk) * (stats.norm.pdf(gw) if W else 1.0)
    xs = qf(np.clip(ndtr(zk), 1e-15, 1 - 1e-15))
    out = []
    for i in range(U_S.shape[0]):
        u = np.empty((gk.size, d))
        u[:, S] = np.clip(U_S[i], PIT_CLIP, 1 - PIT_CLIP)
        u[:, k] = ndtr(gk)
        if W:
            u[:, W[0]] = ndtr(gw)
        mass = (vc.pdf(np.clip(u, 1e-15, 1 - 1e-15)) * jac).reshape(nk, -1).sum(1)
        out.append(crps_discrete(xs[None, :], mass[None, :], y[i:i + 1])[0])
    return np.array(out)


def test_mixed_vine_every_order():
    F = pv.BicopFamily
    B = lambda fam, par, rot=0: pv.Bicop(family=fam, rotation=rot,  # noqa: E731
                                         parameters=np.array(par, float).reshape(-1, 1))
    vc = pv.Vinecop.from_structure(
        structure=pv.RVineStructure.sample(3, seeds=[2]),
        pair_copulas=[[B(F.clayton, [5.0], 270), B(F.bb1, [0.8, 2.5])], [B(F.gumbel, [2.5])]])
    names = ["sinh-arcsinh", "t3", "bimodal"]
    qfs = {j: MARGINALS[names[j]] for j in range(3)}
    n = 60
    U = vc.sample(n, seeds=[102])
    Y = np.column_stack([qfs[j](U[:, j]) for j in range(3)])
    results, n_weighted, cache = [], 0, {}
    for oi, order in enumerate(itertools.permutations(range(3))):
        for pos in (1, 2):
            S, k = list(order[:pos]), order[pos]
            key = (tuple(sorted(S)), k)
            if key not in cache:
                cache[key] = _grid_truth(vc, S, k, U[:, S], Y[:, k], qfs[k])
            est, _, weighted = estimate(vc, S, k, U[:, S], Y[:, k], qfs[k], M_DRAWS, seed=900 + 10 * oi + pos)
            # allowance covers the grid-integration error of the reference (a few 1e-3)
            results.append(((order, pos), *z_scores(est, cache[key], allowance=6e-3)))
            n_weighted += weighted
    assert 0 < n_weighted < len(results), "both exact and weighted paths must be exercised"
    check_cases(results, "mixed vine d=3")


# ---------------------------------------------------------------------------
# Extreme conditioning values on a likelihood-weighted ordering
# ---------------------------------------------------------------------------

def _hard_weighted_case(R, vc):
    """Weighted (S, k) whose conditioning set holds the most strongly dependent pair."""
    d = R.shape[0]
    cands = [(max(abs(R[a, b]) for a, b in itertools.combinations(o[:p], 2)), list(o[:p]), o[p])
             for o in itertools.permutations(range(d)) for p in range(2, d)
             if not is_admissible(vc, list(o[:p]))]
    corr, S, k = max(cands, key=lambda c: c[0])
    a, b = max(itertools.combinations(S, 2), key=lambda ab: abs(R[ab[0], ab[1]]))
    assert corr > 0.85
    return S, k, a, b


def _tail_rows(R, S, a, b, ua, ub_same_direction, n=60):
    U_S = np.full((n, len(S)), 0.5)
    U_S[:, S.index(a)] = ua
    U_S[:, S.index(b)] = ub_same_direction if R[a, b] > 0 else 1.0 - ub_same_direction
    return U_S


def test_extreme_plausible_conditioning(t_model):
    """Strongly dependent pair in the same 0.1% tail: extreme, but likely under the model."""
    R, vc, qfs = t_model
    S, k, a, b = _hard_weighted_case(R, vc)
    U_S = _tail_rows(R, S, a, b, 0.001, 0.001)
    y = t_sample_y(R, S, k, U_S, qfs[k], np.random.default_rng(5))
    est, w, weighted = estimate(vc, S, k, U_S, y, qfs[k], M_DRAWS, seed=1)
    assert weighted and np.median(effective_sample_size(w)) > 100
    zs, _ = z_scores(est, t_truth(R, S, k, U_S, y, qfs[k]), allowance=2e-3)
    assert abs(zs) < 4.0, f"extreme same-tail conditioning off by {zs:.1f} SE"


def test_conflicting_conditioning_needs_and_gets_ess_top_up(t_model):
    """Pair with |corr| ~ 0.9 in opposite 10% tails (very unlikely under the copula).

    With a fixed m = 600 the likelihood weights degenerate (ESS of a few draws)
    and the estimate is biased low.  The adaptive top-up used by the wrapper
    (ESS floor 100, batches of 500, cap 40 000) must remove that bias.  (ESS
    grows linearly in the number of draws, here at ~0.6% efficiency, so the
    floor is reached well below the cap; in more extreme conflicts the cap is
    hit and logged, with ~0.5% bias left at 40 000 draws.)
    """
    from scoringbench.multivariate.convergence import DEFAULT_BATCH_SIZE, DEFAULT_MAX_SAMPLES

    R, vc, qfs = t_model
    S, k, a, b = _hard_weighted_case(R, vc)
    U_S = _tail_rows(R, S, a, b, 0.1, 0.9, n=40)
    y = t_sample_y(R, S, k, U_S, qfs[k], np.random.default_rng(5))
    truth = t_truth(R, S, k, U_S, y, qfs[k])

    est, w, weighted = estimate(vc, S, k, U_S, y, qfs[k], M_DRAWS, seed=1)
    assert weighted and np.median(effective_sample_size(w)) < 20, "case should degenerate without top-up"
    assert (est.mean() - truth.mean()) / truth.mean() < -0.05, "fixed-m estimate expected to be biased low"

    est, info = conditional_crps_term(vc, S, k, U_S, y, lambda rows, U: qfs[k](U), M_DRAWS,
                                      np.random.default_rng(1), min_ess=100.0,
                                      batch=DEFAULT_BATCH_SIZE, max_draws=DEFAULT_MAX_SAMPLES)
    assert info["topped_up"] == len(y) and info["cap_hits"] == 0, info
    zs, _ = z_scores(est, truth, allowance=1e-2)
    assert abs(zs) < 4.0, f"topped-up estimate off by {zs:.1f} SE beyond 1% (info {info})"
