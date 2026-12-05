"""Sample-based cCRPS of the vine-copula wrapper, validated against analytic oracles.

The copula model is ``U ~ C``, ``Y_k = F_k^{-1}(U_k | x)``, so its sequential
conditional is ``Y_k | (y_S, x) = F_k^{-1}(U_k | U_S = u_S)``.  The references
below do NOT use pyvinecopulib's conditional machinery:

* Gaussian copula + Gaussian marginals: ``Y | x`` is multivariate normal, so every
  chain conditional is normal and its CRPS is closed form (Gneiting & Raftery).
  The vine is built on random R-vine structures with the exact partial
  correlations and checked to equal the Gaussian copula density.
* Rotated Clayton (non-exchangeable, so an h1/h2 or argument swap would fail):
  conditional CDFs differentiated by hand from Clayton's closed-form C, CRPS by
  adaptive quadrature.  pyvinecopulib is only used to pin the rotation convention
  by comparing densities.

Monte-Carlo tolerance: 4 standard errors of the mean per-row difference plus a
small allowance for the O(1/m) self-normalisation bias.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

pv = pytest.importorskip("pyvinecopulib")
from scipy import integrate  # noqa: E402
from scipy.stats import multivariate_normal, norm  # noqa: E402

from scoringbench.multivariate.wrappers import (  # noqa: E402
    ChainedMultiOutputWrapper,
    CopulaMultiOutputWrapper,
    IndependentMultiOutputWrapper,
)
from scoringbench.multivariate.wrappers.base_sampler import (  # noqa: E402
    BaseSampler,
    crps_piecewise_linear,
)
from scoringbench.multivariate.wrappers.baselines import chain_orders  # noqa: E402
from scoringbench.multivariate.wrappers.copula_ccrps import (  # noqa: E402
    PIT_CLIP,
    conditional_uniform_draws,
    is_admissible,
    weighted_fair_crps,
)

import torch  # noqa: E402


# ---------------------------------------------------------------------------
# Oracles
# ---------------------------------------------------------------------------

class GaussOracleSampler(BaseSampler):
    """Y | x ~ N(x @ beta + b0, sigma^2) as a fine piecewise-linear CDF."""

    ZGRID = np.linspace(-8.0, 8.0, 4001)
    PHI = norm.cdf(ZGRID)

    def __init__(self, beta=None, b0=0.0, sigma=1.0):
        self._device = "cpu"
        self.beta = None if beta is None else np.asarray(beta, float)
        self.b0, self.sigma = float(b0), float(sigma)

    def fit(self, X, y):
        if self.beta is None:  # least-squares fit when used inside a wrapper
            X = np.asarray(X, float); y = np.asarray(y, float).ravel()
            Xb = np.c_[np.ones(len(X)), X]
            coef, *_ = np.linalg.lstsq(Xb, y, rcond=None)
            self.b0, self.beta = float(coef[0]), coef[1:]
            self.sigma = max(float((y - Xb @ coef).std()), 1e-3)
        return self

    def predict_mean(self, X):
        return np.asarray(X, float) @ self.beta + self.b0

    def _row_cdf_grid(self, X):
        mu = self.predict_mean(X)
        return [self.PHI.copy() for _ in mu], [m + self.sigma * self.ZGRID for m in mu]


def crps_normal(y, mu, sd):
    z = (y - mu) / sd
    return sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / math.sqrt(math.pi))


def gaussian_ccrps(Y, MU, sig, R, order):
    """Closed-form per-row cCRPS for Y|x ~ N(MU, D R D) along ``order``."""
    Sigma = R * np.outer(sig, sig)
    out = np.zeros(Y.shape[0])
    for t, k in enumerate(order):
        S = list(order[:t])
        if not S:
            out += crps_normal(Y[:, k], MU[:, k], sig[k])
            continue
        w = np.linalg.solve(Sigma[np.ix_(S, S)], Sigma[S, k])
        mu_c = MU[:, k] + (Y[:, S] - MU[:, S]) @ w
        out += crps_normal(Y[:, k], mu_c, math.sqrt(Sigma[k, k] - Sigma[k, S] @ w))
    return out


def _partial_corr(R, a, b, cond):
    idx = [a, b] + list(cond)
    P = np.linalg.inv(R[np.ix_(idx, idx)])
    return -P[0, 1] / math.sqrt(P[0, 0] * P[1, 1])


def gaussian_vine(R, structure):
    """Vine on ``structure`` equal to the Gaussian copula with correlation R."""
    d = R.shape[0]
    M = np.asarray(structure.matrix)
    pcs = []
    for t in range(d - 1):
        row = []
        for e in range(d - 1 - t):
            a, b = M[d - 1 - e, e] - 1, M[t, e] - 1
            rho = _partial_corr(R, a, b, [M[j, e] - 1 for j in range(t)])
            row.append(pv.Bicop(family=pv.BicopFamily.gaussian, parameters=np.array([[rho]])))
        pcs.append(row)
    vc = pv.Vinecop.from_structure(structure=structure, pair_copulas=pcs)
    u = np.random.default_rng(0).uniform(0.02, 0.98, size=(200, d)); z = norm.ppf(u)
    gc = multivariate_normal(np.zeros(d), R).pdf(z) / np.prod(norm.pdf(z), axis=1)
    assert np.max(np.abs(vc.pdf(u) / gc - 1)) < 1e-8, "vine != Gaussian copula"
    return vc


def random_corr(d, rng):
    A = rng.normal(size=(d, d + 2))
    C = A @ A.T
    s = np.sqrt(np.diag(C))
    return C / np.outer(s, s)


def make_problem(d, n, rng, sig=None):
    X = rng.normal(size=(n, 3))
    betas, b0 = rng.normal(size=(d, 3)), rng.normal(size=d)
    sig = np.asarray(sig if sig is not None else rng.uniform(0.5, 2.0, size=d), float)
    samplers = [GaussOracleSampler(betas[k], b0[k], sig[k]) for k in range(d)]
    MU = np.column_stack([s.predict_mean(X) for s in samplers])
    return X, MU, sig, samplers


def sample_y(MU, sig, R, rng):
    return MU + rng.multivariate_normal(np.zeros(len(sig)), R, size=MU.shape[0]) * sig


def ccrps_rows(samplers, vc, X, Y, order, m, seed):
    """Per-row copula cCRPS along one order using the package primitives."""
    rng = np.random.default_rng(seed)
    U = np.clip(np.column_stack([s.cdf(X, Y[:, j]) for j, s in enumerate(samplers)]),
                PIT_CLIP, 1 - PIT_CLIP)
    out = np.zeros(len(X))
    for t, k in enumerate(order):
        S = list(order[:t])
        if not S:
            nodes = samplers[k]._node_tensors(X)
            out += crps_piecewise_linear(nodes.edges, nodes.cdf,
                                         torch.as_tensor(Y[:, k], dtype=torch.float64)).numpy()
            continue
        Uk, w, _ = conditional_uniform_draws(vc, S, k, U[:, S], m, rng)
        out += weighted_fair_crps(samplers[k].quantile_batch(X, Uk), w, Y[:, k])
    return out


def assert_mc_close(got, ref, rel_bias=1e-3):
    diff = got - ref
    se = diff.std(ddof=1) / math.sqrt(len(diff))
    tol = 4 * se + rel_bias * abs(ref.mean())
    assert abs(diff.mean()) < tol, f"mean diff {diff.mean():.2e} > tol {tol:.2e}"


# ---------------------------------------------------------------------------
# Estimator
# ---------------------------------------------------------------------------

def test_weighted_fair_crps_matches_bruteforce():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(5, 40)); w = rng.uniform(0.1, 2, size=(5, 40)); y = rng.normal(size=5)
    got = weighted_fair_crps(x, w, y)
    wn = w / w.sum(1, keepdims=True)
    for i in range(5):
        t1 = (wn[i] * np.abs(x[i] - y[i])).sum()
        P = np.outer(wn[i], wn[i]) * np.abs(x[i][:, None] - x[i][None, :])
        assert abs(got[i] - (t1 - 0.5 * P.sum() / (1 - (wn[i] ** 2).sum()))) < 1e-12
    m = x.shape[1]
    fair = (np.abs(x - y[:, None]).mean(1)
            - np.abs(x[:, :, None] - x[:, None, :]).sum((1, 2)) / (2 * m * (m - 1)))
    assert np.allclose(weighted_fair_crps(x, np.ones_like(x), y), fair, atol=1e-12)


# ---------------------------------------------------------------------------
# d=2: Gaussian (closed form) and rotated Clayton (quadrature), both orders
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("rho", [0.3, -0.9])
@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_d2_gaussian(rho, order):
    rng = np.random.default_rng(1)
    R = np.array([[1.0, rho], [rho, 1.0]])
    X, MU, sig, samplers = make_problem(2, 300, rng, sig=[0.7, 1.9])
    Y = sample_y(MU, sig, R, rng)
    vc = gaussian_vine(R, pv.RVineStructure.from_dimension(2))
    assert_mc_close(ccrps_rows(samplers, vc, X, Y, order, 1000, 3),
                    gaussian_ccrps(Y, MU, sig, R, order))


def _clayton_C1(a, b, th):  # dC(a,b)/da for Clayton
    return a ** (-th - 1) * (a ** -th + b ** -th - 1) ** (-1 / th - 1)


def _clayton_pdf(a, b, th):
    return (1 + th) * (a * b) ** (-th - 1) * (a ** -th + b ** -th - 1) ** (-1 / th - 2)


def _rotated_clayton(th, rotation):
    """(Bicop, P(U2<=v|U1=u), P(U1<=w|U2=v)) for pv's rotation convention."""
    bc = pv.Bicop(family=pv.BicopFamily.clayton, rotation=rotation, parameters=np.array([[th]]))
    u = np.random.default_rng(0).uniform(0.05, 0.95, size=(200, 2))
    pdf = bc.pdf(u)
    if np.allclose(pdf, _clayton_pdf(1 - u[:, 0], u[:, 1], th), rtol=1e-8):
        # C(u1,u2) = u2 - C0(1-u1, u2)
        return bc, (lambda v, u1: _clayton_C1(1 - u1, v, th)), \
            (lambda w, u2: 1 - _clayton_C1(u2, 1 - w, th))
    if np.allclose(pdf, _clayton_pdf(u[:, 0], 1 - u[:, 1], th), rtol=1e-8):
        # C(u1,u2) = u1 - C0(u1, 1-u2)
        return bc, (lambda v, u1: 1 - _clayton_C1(u1, 1 - v, th)), \
            (lambda w, u2: _clayton_C1(1 - u2, w, th))
    raise AssertionError("unknown rotation convention")


@pytest.mark.parametrize("rotation", [90, 270])
@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_d2_rotated_clayton(rotation, order):
    th = 3.0
    rng = np.random.default_rng(2)
    X, MU, sig, samplers = make_problem(2, 60, rng, sig=[0.8, 1.6])
    bc, cond2, cond1 = _rotated_clayton(th, rotation)
    # the hand-derived conditional CDF integrates pv's density
    num, _ = integrate.quad(lambda s: bc.pdf(np.array([[0.2, s]]))[0], 0, 0.7)
    assert abs(num - cond2(0.7, 0.2)) < 1e-6
    Y = MU + norm.ppf(bc.sample(60, seeds=[3])) * sig
    vc = pv.Vinecop.from_structure(structure=pv.RVineStructure.from_dimension(2),
                                   pair_copulas=[[bc]])
    got = ccrps_rows(samplers, vc, X, Y, order, 2000, 4)
    first, second = order
    cond = cond2 if second == 1 else cond1
    ref = np.empty(len(Y))
    for i in range(len(Y)):
        u_first = norm.cdf((Y[i, first] - MU[i, first]) / sig[first])
        mu2, s2, y2 = MU[i, second], sig[second], Y[i, second]
        G = lambda z: cond(norm.cdf((z - mu2) / s2), u_first)  # noqa: E731
        a, _ = integrate.quad(lambda z: G(z) ** 2, mu2 - 12 * s2, y2, limit=400)
        b, _ = integrate.quad(lambda z: (1 - G(z)) ** 2, y2, mu2 + 12 * s2, limit=400)
        ref[i] = crps_normal(Y[i, first], MU[i, first], sig[first]) + a + b
    assert_mc_close(got, ref)


# ---------------------------------------------------------------------------
# d=3 / d=4: every order, incl. non-sub-vine prefixes (likelihood weighting)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("d,seed", [(3, 0), (3, 1), (4, 0), (4, 5)])
def test_every_order(d, seed):
    rng = np.random.default_rng(10 + seed)
    R = random_corr(d, rng)
    vc = gaussian_vine(R, pv.RVineStructure.sample(d, seeds=[seed + 1]))
    X, MU, sig, samplers = make_problem(d, 120, rng)
    Y = sample_y(MU, sig, R, rng)
    n_weighted = 0
    for order in itertools.permutations(range(d)):
        n_weighted += not all(is_admissible(vc, list(order[:t])) for t in range(1, d))
        assert_mc_close(ccrps_rows(samplers, vc, X, Y, order, 1000, 5),
                        gaussian_ccrps(Y, MU, sig, R, order))
    # any R-vine has 2^(d-1) closed-form orders; the rest went through weighting
    assert n_weighted == math.factorial(d) - 2 ** (d - 1)


def test_likelihood_weighting_precise():
    rng = np.random.default_rng(7)
    R = random_corr(3, rng)
    vc = gaussian_vine(R, pv.RVineStructure.sample(3, seeds=[1]))
    order = next(o for o in itertools.permutations(range(3))
                 if not is_admissible(vc, list(o[:2])))
    X, MU, sig, samplers = make_problem(3, 400, rng)
    Y = sample_y(MU, sig, R, rng)
    assert_mc_close(ccrps_rows(samplers, vc, X, Y, order, 4000, 8),
                    gaussian_ccrps(Y, MU, sig, R, order), rel_bias=3e-4)


# ---------------------------------------------------------------------------
# Wrapper level
# ---------------------------------------------------------------------------

def test_wrapper_uses_chained_orders_and_matches_closed_form():
    d, seed = 3, 42
    rng = np.random.default_rng(11)
    R = random_corr(d, rng)
    X, MU, sig, samplers = make_problem(d, 300, rng)
    Y = sample_y(MU, sig, R, rng)

    cop = CopulaMultiOutputWrapper(lambda: GaussOracleSampler(), n_draws=1000, seed=seed, n_orders=3)
    cop._d, cop._samplers = d, samplers
    cop._copula = gaussian_vine(R, pv.RVineStructure.sample(d, seeds=[2]))
    got = cop.conditional_crps(X, Y)

    orders = chain_orders(d, 3, seed)
    ch = ChainedMultiOutputWrapper(lambda: GaussOracleSampler(), seed=seed, n_orders=3)
    ch._d = d
    assert [o.tolist() for o in ch._build_orders()] == [o.tolist() for o in orders]
    assert [o["order"] for o in cop.ccrps_diagnostics_["orders"]] == [o.tolist() for o in orders]

    ref_rows = np.mean([gaussian_ccrps(Y, MU, sig, R, o) for o in orders], axis=0)
    # same rows across orders -> loose tolerance on the order-averaged mean
    assert abs(got - ref_rows.mean()) < 0.01 * ref_rows.mean()


def _dependent_dgp(seed=0):
    rng = np.random.default_rng(seed)
    n = 600
    X = rng.normal(size=(n, 3))
    e = rng.multivariate_normal([0, 0], [[1, 0.85], [0.85, 1]], size=n)
    Y = np.c_[X[:, 0] + 0.5 * e[:, 0], X[:, 1] + 0.5 * e[:, 1]]
    return X[:450], X[450:], Y[:450], Y[450:]


def test_fitted_copula_beats_independent_on_dependent_data():
    Xtr, Xte, Ytr, Yte = _dependent_dgp()
    ind = IndependentMultiOutputWrapper(lambda: GaussOracleSampler(), n_draws=200).fit(Xtr, Ytr)
    cop = CopulaMultiOutputWrapper(lambda: GaussOracleSampler(), n_draws=600).fit(Xtr, Ytr)
    c_cop, c_ind = cop.conditional_crps(Xte, Yte), ind.conditional_crps(Xte, Yte)
    assert np.isfinite(c_cop) and c_cop < c_ind
    # conditioning on scrambled predecessors must hurt
    Y_bad = Yte.copy(); np.random.default_rng(1).shuffle(Y_bad[:, 0])
    assert cop.conditional_crps(Xte, Y_bad) > c_cop
