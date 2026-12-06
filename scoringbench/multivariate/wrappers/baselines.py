"""Multivariate wrappers built by composing univariate conditional samplers.

Three composition *modes*, all parameterised by a per-dimension base sampler
(:class:`~.tabpfn_sampler.TabPFNSampler` or
:class:`~.tabicl_sampler.TabICLSampler`), and all sharing one base class so the
plumbing (fit bookkeeping, shape handling, RNG, ensemble assembly) lives in
exactly one place:

* **independent** (:class:`IndependentMultiOutputWrapper`, baseline **A**) — fit
  one base model per target dimension on the *original* covariates and sample
  each dimension independently, then stack into a joint ``(n_test, m, d)``
  ensemble.  The joint is a product of marginals: no learned cross-dimensional
  dependence.

* **copula** (:class:`CopulaMultiOutputWrapper`) — fit the *same* conditional
  marginals ``F_{Y_k|X}`` as the independent model, but glue them with a vine
  copula fit on the PIT pseudo-observations ``u_{ik}=F_{Y_k|X_i}(y_{ik})``.  The
  PITs retain the residual cross-target dependence *not* explained by ``X``;
  sampling draws correlated uniforms from the copula and inverts each
  conditional marginal.  This is the sampling analogue of
  ``ConditionalCopulaTabPFN``.

* **chained** (:class:`ChainedMultiOutputWrapper`, baseline **B**) — the product
  rule ``p(y_1..y_d | x) = Π_k p(y_k | x, y_{<k})``.  Fit dimension ``k`` on
  ``[X, Y_{<k}]`` (teacher forcing); draw the chain jointly, feeding each drawn
  coordinate back into the covariates.  This is the sampling analogue of
  ``ChainedTabPFN``.

All three emit a :class:`MultivariateSamplePrediction` of shape
``(n_test, m, d)``.
"""

from __future__ import annotations

import math
import warnings
from typing import Callable

import numpy as np
import torch

from .. import config as _config
from ..config import N_DRAWS, SEED
from ..convergence import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPSILON,
    DEFAULT_MAX_INSTANCES,
    DEFAULT_MAX_SAMPLES,
    DEFAULT_N_GROUPS,
    assess_sample_prediction,
    log_sample_cap_hit,
)
from ..prediction import MultivariateSamplePrediction
from .base import MultivariateWrapper, as_2d_features, as_2d_targets

# Upper bound on (rows x levels) interpolated in one device call by the copula
# cCRPS, so ESS top-ups with many draws stay within GPU memory.
_CCRPS_INTERP_CELLS = 4_000_000

# A sampler factory: called with no args, returns a fresh per-dim sampler that
# implements .fit(X, y), .sample(X, n, rng) -> (n_test, n), and (for the copula
# mode) .cdf(X, y) / .quantile(X, u).
SamplerFactory = Callable[[], object]


def chain_orders(d: int, n_orders: int, seed: int,
                 order: list[int] | None = None) -> list[np.ndarray]:
    """Seeded chain permutations used for cCRPS (identity first).

    Shared by the chained wrapper (which fits one chain per order) and the
    copula wrapper (which scores its single joint along the *same* orders), so
    their ``conditional_crps`` values use identical factorizations.  ``order``
    pins a single explicit permutation.
    """
    if order is not None:
        return [np.asarray(order, dtype=int)]
    orders = [np.arange(d)]                             # identity: stable anchor
    perm_rng = np.random.default_rng(int(seed) + 202)
    seen = {tuple(orders[0].tolist())}
    # Draw distinct permutations where feasible; fall back to duplicates
    # only when d is too small to supply n_orders unique orders.
    attempts = 0
    while len(orders) < n_orders and attempts < 50 * n_orders:
        cand = perm_rng.permutation(d)
        attempts += 1
        key = tuple(cand.tolist())
        if key in seen and len(seen) < math.factorial(d):
            continue
        seen.add(key)
        orders.append(cand)
    while len(orders) < n_orders:                       # d tiny: allow repeats
        orders.append(perm_rng.permutation(d))
    return orders


# ---------------------------------------------------------------------------
# Shared base: per-dimension composition of univariate samplers
# ---------------------------------------------------------------------------

class _ComposedMultiOutputWrapper(MultivariateWrapper):
    """Common machinery for the independent / copula / chained wrappers.

    Subclasses implement :meth:`_fit_dims` (train the per-dimension samplers)
    and :meth:`_draw` (produce the ``(n_test, m, d)`` ensemble).  Everything
    else — coercion, seeding, dimension bookkeeping, and packaging into a
    :class:`MultivariateSamplePrediction` — is shared here.
    """

    #: Max number of *replicated* rows (``n_test * draws``) pushed through a
    #: single base-model forward pass.  Draw generation is chunked over the test
    #: rows so the model never sees more than this many rows at once, bounding
    #: peak memory (a 600-row test set × 300 draws would otherwise materialize a
    #: 180k-row forward pass + intermediate arrays in one shot).
    ROW_BATCH: int = 20_000

    def __init__(self, sampler_factory: SamplerFactory, n_draws: int = int(N_DRAWS),
                 seed: int = int(SEED)):
        self._make_sampler = sampler_factory
        self._n_draws = int(n_draws)
        self._seed = int(seed)
        self._samplers: list = []
        self._d: int | None = None

    # -- shared row-chunking helper -------------------------------------
    def _row_chunk_size(self, m: int) -> int:
        """Number of *test rows* per draw chunk so ``rows * m <= ROW_BATCH``."""
        m = max(int(m), 1)
        return max(1, int(self.ROW_BATCH) // m)

    # -- subclass hooks --------------------------------------------------
    def _fit_dims(self, X: np.ndarray, Y: np.ndarray) -> None:
        """Train ``self._samplers`` (and any auxiliary state) from ``(X, Y)``."""
        raise NotImplementedError

    def _draw(self, X: np.ndarray, m: int, rng: np.random.Generator) -> np.ndarray:
        """Return an ``(n_test, m, d)`` ensemble of draws for the rows of ``X``."""
        raise NotImplementedError

    # -- shared fit / predict -------------------------------------------
    def fit(self, X, Y) -> "_ComposedMultiOutputWrapper":
        X = as_2d_features(X)
        Y = as_2d_targets(Y)
        self._d = Y.shape[1]
        self._samplers = []
        self._fit_dims(X, Y)
        return self

    def predict_ensemble(self, X) -> MultivariateSamplePrediction:
        """Draw the initial ensemble, then adaptively top up until R̂ converges.

        After the initial ``_n_draws`` draws, if ``config.CONV_ENABLED`` is set
        the multivariate R̂ (Vats & Knudson 2020, det-form) is evaluated on a
        subsample of test instances.  Additional draws are collected in
        ``DEFAULT_BATCH_SIZE`` chunks until R̂ < ``DEFAULT_EPSILON`` or
        ``DEFAULT_MAX_SAMPLES`` is reached.  There is no wall-clock budget.  If
        the cap is hit without converging it is recorded via
        :func:`log_sample_cap_hit`.  No draws are discarded (i.i.d. MC, not MCMC).
        """
        X = as_2d_features(X)
        rng = np.random.default_rng(self._seed)
        samples = np.asarray(self._draw(X, self._n_draws, rng), dtype=np.float64)

        if not getattr(_config, "CONV_ENABLED", False):
            return MultivariateSamplePrediction(samples=samples)

        last_rhat: float | None = None
        while samples.shape[1] < DEFAULT_MAX_SAMPLES:
            pred_tmp = MultivariateSamplePrediction(samples=samples)
            try:
                diag = assess_sample_prediction(
                    pred_tmp,
                    n_groups=DEFAULT_N_GROUPS,
                    epsilon=DEFAULT_EPSILON,
                    max_instances=DEFAULT_MAX_INSTANCES,
                )
            except ValueError as exc:
                warnings.warn(
                    f"convergence check skipped (adaptive top-up): {exc}",
                    RuntimeWarning, stacklevel=2,
                )
                break
            last_rhat = diag.rhat_max
            if diag.rhat_max < DEFAULT_EPSILON:
                break
            extra = np.asarray(self._draw(X, DEFAULT_BATCH_SIZE, rng), dtype=np.float64)
            samples = np.concatenate([samples, extra], axis=1)
        else:
            # Cap reached without a convergence/exception break -> not converged.
            log_sample_cap_hit(
                model=type(self).__name__,
                n_samples=int(samples.shape[1]),
                rhat_max=last_rhat,
            )

        return MultivariateSamplePrediction(samples=samples)


# ---------------------------------------------------------------------------
# Mode A: independent per-dimension
# ---------------------------------------------------------------------------

class IndependentMultiOutputWrapper(_ComposedMultiOutputWrapper):
    """Predict each target dimension independently (baseline A)."""

    def _fit_dims(self, X, Y):
        for k in range(self._d):
            s = self._make_sampler()
            s.fit(X, Y[:, k])
            self._samplers.append(s)

    def _draw(self, X, m, rng):
        per_dim = []
        for k in range(self._d):
            # (n_test, m); independent stream per dimension.
            draws_k = self._samplers[k].sample(X, m, rng=rng)
            per_dim.append(np.asarray(draws_k, dtype=np.float64))
        # Stack along a new last axis -> (n_test, m, d).
        return np.stack(per_dim, axis=-1)

    def conditional_crps(self, X, Y) -> float:
        """Conditional CRPS (cCRPS) of the independent model's joint.

        cCRPS factorizes the joint via the chain rule and sums the univariate
        CRPS of each sequential conditional ``p(y_{π(t)} | y_{π(<t)}, x)``.  The
        independent model *asserts* no cross-target dependence — each marginal is
        fit on the features only, so its conditional ``p(y_k | y_{<t}, x)`` equals
        the marginal ``p(y_k | x)`` regardless of the earlier coordinates.  The
        chain-rule conditionals therefore collapse to the marginals and cCRPS is
        exactly the **summed marginal CRPS** (order-independent):

            cCRPS(P̂_indep, y | x) = Σ_k CRPS( F_{Y_k|X}, y_k ).

        This needs **no distributional assumption** — the marginals are genuine
        conditional CDFs read in closed form via :meth:`BaseSampler.crps` — so,
        unlike a native joint sampler (e.g. ``forest_diffusion``, which exposes no
        per-coordinate conditional CDF), the independent baseline *can* report
        cCRPS.  Reporting it alongside the chained wrapper's cCRPS is a
        fair comparison: both are scored under the same strictly proper joint
        rule against the same realized targets, so the gap is precisely the value
        of conditioning on previous targets (``cCRPS`` ≠ summed marginal CRPS for
        a dependence-aware model; equal, by construction, for this one).

        Parameters
        ----------
        X : (n_test, p) array-like
            Test covariates (already imputed by the CV harness).
        Y : (n_test, d) array-like
            Observed test targets.

        Returns
        -------
        float
            Mean over test instances of ``Σ_k CRPS_k``.  Lower is better.
        """
        if not self._samplers:
            raise RuntimeError("conditional_crps requires a fitted wrapper.")
        X = as_2d_features(X)
        Y = as_2d_targets(Y)
        if Y.shape[1] != self._d:
            raise ValueError(
                f"Y has {Y.shape[1]} targets but the wrapper was fit on d={self._d}."
            )
        ccrps = np.zeros(X.shape[0], dtype=np.float64)
        for target_dim in range(self._d):
            ccrps += np.asarray(
                self._samplers[target_dim].crps(X, Y[:, target_dim]), dtype=np.float64)
        return float(ccrps.mean())


# ---------------------------------------------------------------------------
# Mode B: copula over conditional marginals
# ---------------------------------------------------------------------------

class CopulaMultiOutputWrapper(_ComposedMultiOutputWrapper):
    """Glue the independent conditional marginals with a vine copula.

    Marginals ``F_{Y_k|X}`` are fit exactly as in the independent wrapper (each
    conditioned on the *features only*).  The training PITs
    ``u_{ik}=F_{Y_k|X_i}(y_{ik})`` capture the residual cross-target dependence
    a per-dimension model cannot; a vine copula (``pyvinecopulib``) is fit on
    them.  To sample we draw correlated uniforms ``u* ~ copula`` (shared across
    dimensions for a given draw) and invert each conditional marginal via the
    sampler's monotone-PCHIP :meth:`quantile`.

    Robustness details
    ------------------
    * **Family set.**  The vine is fit with local-likelihood transformation
      kernel (TLL) pair-copulas: fully nonparametric, capturing dependence
      shapes no parametric family can, at the cost of a heavier fit.
    * **Out-of-fold PITs.**  For a TFM, ``fit(X, Y)`` loads ``(X, Y)`` into the
      in-context training set, so an *in-sample* PIT ``F_{Y_k|X_i}(y_{ik})`` is
      evaluated with row ``i`` still in the model's context.  Those PITs are
      biased (over-concentrated) and bias the copula fit on them.  We therefore
      cross-fit the pseudo-observations: the training rows are split into
      ``n_pit_folds`` internal folds, each fold's PITs are computed from a
      marginal fit on the *other* folds only, and the copula is fit on the
      pooled out-of-fold PITs.  The marginals used to invert at sampling time
      are still fit on the full training data -- cross-fitting only de-biases
      the dependence estimate, not the predictive marginals.
    * **PIT jitter.**  TabPFN's piecewise bar CDF (and degenerate constant rows)
      produce *tied* pseudo-observations, which make a vine see spurious
      independence.  A tiny reproducible uniform jitter (``pit_jitter``) breaks
      those ties before fitting without materially perturbing the ranks.
    """

    def __init__(self, sampler_factory, n_draws=int(N_DRAWS), seed=int(SEED),
                 pit_jitter: float = 1e-4, num_threads: int = 1,
                 n_pit_folds: int = 5, n_orders: int = 3,
                 ccrps_draws: int | None = None, ccrps_min_ess: float = 100.0):
        super().__init__(sampler_factory, n_draws=n_draws, seed=seed)
        self._pit_jitter = float(pit_jitter)
        self._num_threads = int(num_threads)
        self._n_pit_folds = int(n_pit_folds)
        # cCRPS is scored along the same seeded orders as the chained wrapper.
        self._n_orders = max(1, int(n_orders))
        self._ccrps_draws = int(ccrps_draws) if ccrps_draws else int(n_draws)
        # ESS floor of the adaptive top-up on likelihood-weighted cCRPS terms
        # (active when config.CONV_ENABLED, like the R-hat top-up of the draws).
        self._ccrps_min_ess = float(ccrps_min_ess)
        self._copula = None
        #: Per-order diagnostics of the last ``conditional_crps`` call.
        self.ccrps_diagnostics_: dict | None = None

    def _oof_pits(self, X, Y):
        """Out-of-fold PIT pseudo-observations ``U`` of shape ``(n, d)``.

        Internal ``n_pit_folds``-fold cross-fitting: for each fold a fresh
        sampler is fit on the *other* folds and used to PIT the held-out rows,
        so no row is ever PITted by a model that had it in context.  Falls back
        to in-sample PITs (with a warning) when there are too few rows to split.
        """
        from sklearn.model_selection import KFold

        n = X.shape[0]
        U = np.empty((n, self._d), dtype=np.float64)

        n_folds = self._n_pit_folds
        if n_folds < 2 or n < 2 * n_folds:
            warnings.warn(
                f"copula: out-of-fold PITs disabled (n={n}, n_pit_folds="
                f"{self._n_pit_folds}); falling back to in-sample PITs, which "
                "bias the copula for in-context (TFM) marginals.",
                RuntimeWarning, stacklevel=2,
            )
            for k in range(self._d):
                U[:, k] = self._samplers[k].cdf(X, Y[:, k])
            return np.clip(U, 1e-6, 1 - 1e-6)

        kf = KFold(n_splits=n_folds, shuffle=True, random_state=self._seed)
        for train_idx, test_idx in kf.split(X):
            X_tr, X_te = X[train_idx], X[test_idx]
            for k in range(self._d):
                s = self._make_sampler()
                s.fit(X_tr, Y[train_idx, k])           # fit WITHOUT the held-out rows
                U[test_idx, k] = s.cdf(X_te, Y[test_idx, k])
        return np.clip(U, 1e-6, 1 - 1e-6)

    def _fit_dims(self, X, Y):
        import pyvinecopulib as pv

        # Marginals used for inversion at sampling time: fit on the FULL training
        # data, conditioning on features only (as in the independent wrapper).
        for k in range(self._d):
            s = self._make_sampler()
            s.fit(X, Y[:, k])
            self._samplers.append(s)

        if self._d == 1:
            self._copula = None
            return

        # Dependence estimate uses OUT-OF-FOLD PITs so no row is PITted while in
        # its own marginal's (in-context) training set -- see _oof_pits.
        U = self._oof_pits(X, Y)

        # -- break PIT ties so the vine sees strictly-continuous pseudo-obs.
        # TabPFN's bar CDF is piecewise, and degenerate/constant conditional
        # rows collapse whole groups of PITs onto identical values; a vine fit
        # on tied ranks yields degenerate rank correlations and spurious
        # independence.  A tiny reproducible uniform jitter (rank-preserving in
        # expectation) restores continuity without materially moving the ranks.
        if self._pit_jitter > 0.0:
            jit_rng = np.random.default_rng(self._seed + 101)
            U = U + jit_rng.uniform(-self._pit_jitter, self._pit_jitter, size=U.shape)
            U = np.clip(U, 1e-6, 1 - 1e-6)

        # Local-likelihood transformation kernel (TLL) pair-copulas: fully
        # nonparametric, captures dependence shapes no parametric family can,
        # at the cost of a heavier fit.
        controls = pv.FitControlsVinecop(
            family_set=[pv.BicopFamily.tll], num_threads=self._num_threads)
        self._copula = pv.Vinecop.from_data(U, controls=controls)

    def _draw(self, X, m, rng):
        n_test = X.shape[0]
        # One correlated uniform vector per (test row, draw).  Draw n_test*m
        # copula uniforms, then invert each dimension's conditional marginal at
        # the replicated covariates so every draw shares the same dependence.
        n = n_test * m
        if self._copula is None:
            U = rng.random((n, self._d))
        else:
            seed = int(rng.integers(0, 2**31 - 1))
            U = np.asarray(self._copula.simulate(n, seeds=[seed]), dtype=np.float64)
            U = np.clip(U, 1e-6, 1 - 1e-6)

        # Invert the conditional marginals.  The predictive law F_{Y_k|X_i}
        # depends only on the *covariates*, so each of the n_test distinct rows
        # needs exactly ONE model forward pass — not m replicated copies.  The
        # copula uniforms are laid out row-major (row r, draw j at r*m + j), so
        # reshaping U[:, k] to (n_test, m) groups every draw for a given test
        # row into one CDF-inversion batch.  quantile_batch builds each row's
        # conditional CDF once and inverts all m levels against it, collapsing
        # the old (n_test * m)-row forward pass down to n_test rows.
        out = np.empty((n_test, m, self._d), dtype=np.float64)
        for k in range(self._d):
            U_k = U[:, k].reshape(n_test, m)            # (n_test, m) levels
            out[:, :, k] = self._samplers[k].quantile_batch(X, U_k)
        return out

    def conditional_crps(self, X, Y) -> float:
        """Sample-based conditional CRPS (cCRPS) of the copula joint.

        Same definition and orders as :meth:`ChainedMultiOutputWrapper.conditional_crps`
        (``Σ_t CRPS(P̂(y_{π(t)} | y_{π(<t)}, x), y_{π(t)})``, teacher-forced on the
        observed earlier targets, averaged over the seeded orders of
        :func:`chain_orders`).  For the copula model the sequential conditional is

            Y_k | (Y_S = y_S, x) = F_k^{-1}( U_k | U_S = u_S ),  u_S = F_S(y_S | x),

        so each term is the fair CRPS of draws of ``U_k`` from the fitted vine's
        conditional ``C_{k|S}(· | u_S)`` mapped through the conditional marginal
        quantile ``F_k^{-1}``.  The first chain coordinate uses the closed-form
        marginal CRPS.  Lower is better.

        Why this is sampled rather than computed from h-functions
        ---------------------------------------------------------
        A vine provides h-functions (Rosenblatt steps) only along its own
        sampling sequence ``σ``: the conditional CDF of each variable given the
        variables drawn *before it in σ*.  A chain order ``π`` that does not
        follow ``σ`` needs ``C_{k|S}`` for sets that are not a prefix of ``σ``.
        Then other variables ``W`` sit between ``S`` and ``k`` in the vine and
        must be integrated out:

            C_{k|S}(v | u_S) = ∫ C_{k|S,W}(v | u_S, u_W) · c(u_W | u_S) du_W.

        That integral has no closed form.  Any R-vine on ``d`` variables admits a
        closed-form ``C_{k|S}`` for every prefix of only ``2^(d-1)`` of the
        ``d!`` orders (4/6 at d=3, 8/24 at d=4).  Refitting a vine per order is
        not an option: simplified vines are not closed under restructuring, so
        that would score a different model.

        The CRPS does not need ``C_{k|S}`` as a formula, only draws from it.
        Drawing ``u_W`` and ``u_k`` jointly and keeping ``u_k`` marginalises
        ``W`` by Monte Carlo.  Every step uses only h-functions along ``σ``,
        which always exist:

        * ``S`` is a sub-vine (a sampling-order tail): reorient the vine so ``S``
          is drawn first, then draw the remaining variables forward by inverse
          h-functions (``Vinecop.sample_conditional``).  The ``u_k`` column is an
          exact draw from ``C_{k|S}``.  Equal weights.
        * ``S`` is not a sub-vine: draw the largest sub-vine ``A ⊆ S`` first,
          then walk ``σ``.  Free variables are drawn by inverse h-functions;
          each ``s ∈ S \\ A`` is clamped to its observed ``u_s`` and multiplies
          the importance weight by its conditional density along ``σ``.  The
          proposal times the weight is the vine's own density factorisation
          with the observed values plugged in, so the normalised weights
          target ``p(u_k, u_W | u_S)`` exactly (likelihood weighting, Bayes).

        Example: D-vine ``0 – 1 – 2`` (1 in the middle), order ``π = (0, 2, 1)``.

        * Position 2 needs ``C(2 | 0) = ∫ C(2 | 0, 1) c(1 | 0) du_1``, which has
          no closed form.  ``{0}`` is a sub-vine, so draw ``u_1 ~ c(1 | u_0)``,
          then ``u_2 ~ C(2 | u_0, u_1)``, both by inverse h-functions.  Keeping
          ``u_2`` gives exact draws from ``C(2 | 0)``; the integral over ``u_1``
          is never written down.
        * Position 3 needs ``U_1 | U_0 = u_0, U_2 = u_2``.  ``{0, 2}`` is not a
          sub-vine, because the vine draws 1 before 2.  Draw ``u_1 ~ c(1 | u_0)``,
          keep ``u_2`` fixed, and weight by ``c(u_2 | u_0, u_1)``.  By Bayes,
          ``p(u_1 | u_0, u_2) ∝ c(u_1 | u_0) · c(u_2 | u_0, u_1)`` = proposal ×
          weight.

        The result is the cCRPS of the fitted copula model itself, for every
        order and every ``d``, up to Monte-Carlo error: ``O(1/√m)`` noise, an
        ``O(1/m)`` self-normalisation bias in the weighted case, and an
        ``O(δ²)`` finite-difference error in the weights.  It is validated
        against closed-form Gaussian-copula and rotated-Clayton conditionals in
        ``tests/multivariate/test_copula_ccrps.py``, including all orders at d=3
        and d=4 that have no closed form.

        **Adaptive top-up.**  When the conditioning values are very unlikely
        under the fitted copula, the likelihood weights can degenerate onto a
        few draws, and the self-normalisation bias (``O(1/ESS)``) is then no
        longer small.  As the importance-sampling analogue of the R-hat top-up
        of the joint draws (and under the same ``config.CONV_ENABLED`` switch),
        rows whose effective sample size is below ``ccrps_min_ess`` get
        ``DEFAULT_BATCH_SIZE`` more draws at a time until the ESS reaches it or
        ``DEFAULT_MAX_SAMPLES`` draws are used; rows still below it are logged
        as cap hits.  Exact (unweighted) positions are never topped up.
        Per-order diagnostics (rows topped up, cap hits, largest draw count,
        smallest ESS) are stored in ``ccrps_diagnostics_``.  See
        :mod:`.copula_ccrps` for the estimator.
        """
        from .base_sampler import crps_piecewise_linear
        from .copula_ccrps import PIT_CLIP, conditional_crps_term

        if not self._samplers:
            raise RuntimeError("conditional_crps requires a fitted copula wrapper.")
        X = as_2d_features(X)
        Y = as_2d_targets(Y)
        if Y.shape[1] != self._d:
            raise ValueError(
                f"Y has {Y.shape[1]} targets but the wrapper was fit on d={self._d}."
            )
        n_test, m = X.shape[0], int(self._ccrps_draws)

        # Observed PITs u_k = F_k(y_k | x), clipped like the sampling path.
        U_obs = np.column_stack([
            np.asarray(self._samplers[k].cdf(X, Y[:, k]), dtype=np.float64)
            for k in range(self._d)
        ])
        U_obs = np.clip(U_obs, PIT_CLIP, 1 - PIT_CLIP)
        marginal_crps: list[np.ndarray | None] = [None] * self._d   # cached per target

        # One model forward pass per target: the per-row CDF nodes are built
        # once for all test rows and reused by every chain order and every
        # ESS top-up round (which only needs a subset of rows).  Re-running the
        # model on row subsets is wasteful and, on GPU, unsafe.
        nodes_by_target: dict[int, object] = {}

        def node_cache(k):
            if k not in nodes_by_target:
                nodes_by_target[k] = self._samplers[k]._node_tensors(X)
            return nodes_by_target[k]

        def quantile(k, rows, U):
            nodes = node_cache(k)
            sampler = self._samplers[k]
            idx = torch.as_tensor(np.asarray(rows), dtype=torch.long, device=nodes.cdf.device)
            cdf, edges = nodes.cdf.index_select(0, idx), nodes.edges.index_select(0, idx)
            U = np.asarray(U, dtype=np.float64)
            out = np.empty(U.shape, dtype=np.float64)
            step = max(1, _CCRPS_INTERP_CELLS // max(1, U.shape[0]))   # bound device memory
            for c0 in range(0, U.shape[1], step):
                u_t = torch.as_tensor(U[:, c0:c0 + step], dtype=cdf.dtype, device=cdf.device)
                out[:, c0:c0 + step] = sampler._interp_rows(cdf, edges, u_t).detach().cpu().numpy()
            return out

        rng = np.random.default_rng(self._seed + 303)
        min_ess = self._ccrps_min_ess if getattr(_config, "CONV_ENABLED", False) else None
        orders = chain_orders(self._d, self._n_orders, self._seed)
        per_order = np.zeros(len(orders), dtype=np.float64)
        diagnostics = []
        for order_index, order in enumerate(orders):
            order = [int(o) for o in order]
            ccrps = np.zeros(n_test, dtype=np.float64)
            stats = {"weighted_positions": 0, "topped_up": 0, "cap_hits": 0,
                     "max_draws_used": m, "min_ess": float(m)}
            for position, k in enumerate(order):
                if position == 0 or self._copula is None:
                    # No conditioning (first coordinate, or d == 1): marginal CRPS.
                    if marginal_crps[k] is None:
                        nodes = node_cache(k)
                        y_t = torch.as_tensor(Y[:, k], dtype=nodes.edges.dtype,
                                              device=nodes.edges.device)
                        marginal_crps[k] = crps_piecewise_linear(
                            nodes.edges, nodes.cdf, y_t).detach().cpu().numpy()
                    ccrps += marginal_crps[k]
                    continue
                S = order[:position]
                term, info = conditional_crps_term(
                    self._copula, S, k, U_obs[:, S], Y[:, k],
                    lambda rows, U, k=k: quantile(k, rows, U),
                    m, rng, num_threads=self._num_threads, min_ess=min_ess,
                    batch=DEFAULT_BATCH_SIZE, max_draws=DEFAULT_MAX_SAMPLES)
                ccrps += term
                if info["weighted"]:
                    stats["weighted_positions"] += 1
                    stats["topped_up"] += info["topped_up"]
                    stats["cap_hits"] += info["cap_hits"]
                    stats["max_draws_used"] = max(stats["max_draws_used"], info["max_draws_used"])
                    stats["min_ess"] = min(stats["min_ess"], info["min_ess"])
            per_order[order_index] = float(ccrps.mean())
            diagnostics.append({"order": order, **stats})
        self.ccrps_diagnostics_ = {"draws": m, "min_ess_target": min_ess, "orders": diagnostics}
        topped = sum(o["topped_up"] for o in diagnostics)
        caps = sum(o["cap_hits"] for o in diagnostics)
        if topped:
            print(f"    [copula cCRPS] ESS top-up: {topped} row-terms topped up "
                  f"(max {max(o['max_draws_used'] for o in diagnostics)} draws), "
                  f"{caps} still below ESS {min_ess:g} at the cap", flush=True)
        if caps:
            log_sample_cap_hit(model=f"{type(self).__name__}.conditional_crps (ESS < {min_ess:g} on {caps} row-terms)",
                               n_samples=DEFAULT_MAX_SAMPLES, rhat_max=None)
        return float(per_order.mean())


# ---------------------------------------------------------------------------
# Mode C: Bayes-chained (regressor chain / product rule)
# ---------------------------------------------------------------------------

class ChainedMultiOutputWrapper(_ComposedMultiOutputWrapper):
    """Chain dimensions via the product rule, sampling jointly (baseline B).

    Training: for a chain order ``π`` dimension ``π(t)`` is fit on
    ``[X, Y_{π(<t)}]`` using the *true* previous targets (teacher forcing).
    Prediction: draws are generated one coordinate at a time along ``π``,
    feeding each drawn coordinate back into the covariates for the next — so the
    joint ensemble reflects the learned dependence.

    Order robustness
    ----------------
    The chain-rule factorization ``p(y|x)=Π_t p(y_{π(t)}|x, y_{π(<t)})`` is exact
    for *any* permutation ``π``, but with imperfect conditional models the
    *sampled* joint is order-dependent: errors compound down the chain (a form
    of exposure bias, since we teacher-force on true targets at fit time but
    feed *drawn* targets at sample time).  A single arbitrary order can there­
    fore bias the dependence structure.  To desensitise the estimate we fit
    ``n_orders`` independent chains under different (seeded) random permutations
    and split the ``m`` draws across them, so the returned ensemble mixes the
    per-order joints.  ``n_orders=1`` recovers the classic single-chain
    behaviour; ``order`` pins an explicit permutation (and forces
    ``n_orders=1``).

    Parameters
    ----------
    n_orders:
        Number of random chain permutations to average over (draws are split
        as evenly as possible across them).
    order:
        Optional explicit permutation of ``range(d)``.  When given, a single
        chain is fit in exactly that order.
    """

    def __init__(self, sampler_factory, n_draws=int(N_DRAWS), seed=int(SEED),
                 n_orders: int = 3, order: list[int] | None = None):
        super().__init__(sampler_factory, n_draws=n_draws, seed=seed)
        self._order = None if order is None else [int(i) for i in order]
        self._n_orders = 1 if self._order is not None else max(1, int(n_orders))
        self._orders: list[np.ndarray] = []
        # One list of d samplers per chain order; self._samplers[o][t] is the
        # sampler for the t-th position of order o.
        self._chains: list[list] = []

    def _build_orders(self) -> list[np.ndarray]:
        """Seeded chain permutations (identity first for reproducible baseline)."""
        return chain_orders(self._d, self._n_orders, self._seed, order=self._order)

    def _fit_dims(self, X, Y):
        self._orders = self._build_orders()
        self._chains = []
        for order in self._orders:
            chain = []
            for position, target_dim in enumerate(order):
                preceding_dims = order[:position]       # dims placed before this one
                # Augment covariates with the TRUE earlier targets in this
                # order (teacher forcing), matching the sampling-time layout.
                X_aug = (X if position == 0
                         else np.concatenate([X, Y[:, preceding_dims]], axis=1))
                sampler = self._make_sampler()
                sampler.fit(X_aug, Y[:, target_dim])
                chain.append(sampler)
            self._chains.append(chain)
        # Keep a flat sampler list too so shared introspection still works.
        self._samplers = [sampler for chain in self._chains for sampler in chain]

    def _draw_one_order(self, X, order, chain, m, rng):
        """``(n_test, m, d)`` draws for a single chain order.

        The **first** chain dimension conditions on the covariates *only*, so
        all ``m`` draws of a given test row share one predictive law: we draw it
        with a single ``sample(X, m)`` forward pass over the ``n_test`` distinct
        rows (the fast independent-style path) instead of replicating rows.

        Every **subsequent** dimension is teacher-forced on the *drawn* earlier
        coordinates, so its augmented covariates ``[X, y_{<t}]`` genuinely
        differ across draws — the ``n_test * m`` forward pass is intrinsic to
        autoregressive sampling and cannot be collapsed.  Those steps are
        row-chunked so no single forward pass exceeds ``ROW_BATCH`` replicated
        rows; each chunk costs ``d - 1`` forward passes.
        """
        n_test = X.shape[0]
        drawn = np.empty((n_test, m, self._d), dtype=np.float64)

        # -- dim 0: covariates only -> one fwd pass over n_test rows, m draws.
        k0 = int(order[0])
        drawn[:, :, k0] = np.asarray(chain[0].sample(X, m, rng=rng),
                                     dtype=np.float64)
        if self._d == 1:
            return drawn

        # -- dims 1..d-1: autoregressive, teacher-forced on the drawn earlier
        # coordinates.  Replicate rows m times (row r, draw j at r*m + j) and
        # walk the remaining chain, feeding each new coordinate back in.
        rows_per_chunk = self._row_chunk_size(m)
        for r0 in range(0, n_test, rows_per_chunk):
            r1 = min(r0 + rows_per_chunk, n_test)
            X_rep = np.repeat(X[r0:r1], m, axis=0)      # ((r1-r0)*m, p)
            # Seed the augmented covariates with dim-0's already-drawn values
            # in the layout the chain expects (order[:1] placed first).
            y0 = drawn[r0:r1, :, k0].reshape(-1)        # ((r1-r0)*m,)
            X_aug = np.concatenate([X_rep, y0[:, None]], axis=1)
            for t in range(1, len(order)):
                k = int(order[t])
                draw_k = chain[t].sample(X_aug, 1, rng=rng)[:, 0]
                drawn[r0:r1, :, k] = draw_k.reshape(r1 - r0, m)
                X_aug = np.concatenate([X_aug, draw_k[:, None]], axis=1)
        return drawn

    def conditional_crps(self, X, Y) -> float:
        """Conditional CRPS (cCRPS) of the chained joint predictive law.

        The chain-rule factorization ``p(y | x) = Π_t p(y_{π(t)} | y_{π(<t)}, x)``
        turns the joint into a sequence of *univariate* conditionals.  The cCRPS
        (Roordink & Hess 2023) is the sum of the univariate CRPS of each of those
        sequential conditionals, evaluated against the observed coordinate while
        conditioning on the **observed** earlier coordinates (teacher forcing on
        the true ``y_{π(<t)}``, not on drawn values)::

            cCRPS(P̂, y | x) = Σ_t CRPS( P̂(y_{π(t)} | y_{π(<t)}, x), y_{π(t)} ).

        This is a strictly proper scoring rule for the *joint* law and, unlike the
        sum of marginal CRPS, genuinely rewards the learned cross-target
        dependence (each conditional sees the true preceding targets).  Each
        per-coordinate CRPS is read off the base sampler's piecewise-linear
        predictive CDF in closed form via :meth:`BaseSampler.crps` — a true CRPS
        with no Gaussian assumption and no Monte-Carlo sampling, the direct
        analogue of the univariate benchmark's CRPS.

        Because the conditioning is on *observed* targets (available only at
        scoring time, with the realised ``y``), cCRPS is a property of the fitted
        conditional chain, not of the emitted sample ensemble — so it lives here
        on the chained wrapper rather than in the sample-based ``metrics`` module,
        and is reported **only** for chained models.  When the wrapper averages
        over ``n_orders`` permutations, the cCRPS is averaged over the orders
        (each order is an exact, equivalent factorization of the same joint).

        Parameters
        ----------
        X : (n_test, p) array-like
            Test covariates (already imputed by the CV harness).
        Y : (n_test, d) array-like
            Observed test targets.

        Returns
        -------
        float
            Mean over test instances of ``Σ_t CRPS_t``, averaged over chain
            orders.  Lower is better.
        """
        if not self._chains:
            raise RuntimeError("conditional_crps requires a fitted chained wrapper.")
        X = as_2d_features(X)
        Y = as_2d_targets(Y)
        if Y.shape[1] != self._d:
            raise ValueError(
                f"Y has {Y.shape[1]} targets but the wrapper was fit on d={self._d}."
            )
        n_test = X.shape[0]

        per_order = np.zeros(len(self._chains), dtype=np.float64)
        for order_index, (order, chain) in enumerate(zip(self._orders, self._chains)):
            ccrps = np.zeros(n_test, dtype=np.float64)
            for position, target_dim in enumerate(order):
                preceding_dims = order[:position]
                # Condition each sequential conditional on the TRUE earlier
                # targets (teacher forcing), matching the fit-time augmentation.
                X_aug = (X if position == 0
                         else np.concatenate([X, Y[:, preceding_dims]], axis=1))
                ccrps += np.asarray(
                    chain[position].crps(X_aug, Y[:, target_dim]), dtype=np.float64)
            per_order[order_index] = float(ccrps.mean())
        return float(per_order.mean())

    def _draw(self, X, m, rng):
        if len(self._chains) == 1:
            return self._draw_one_order(X, self._orders[0], self._chains[0], m, rng)
        # Split the m draws as evenly as possible across the chain orders and
        # concatenate the per-order sub-ensembles along the draw axis.  Mixing
        # the per-order joints averages out any single order's exposure bias.
        n_orders = len(self._chains)
        base, extra = divmod(m, n_orders)
        counts = [base + (1 if o < extra else 0) for o in range(n_orders)]
        parts = [
            self._draw_one_order(X, order, chain, cnt, rng)
            for order, chain, cnt in zip(self._orders, self._chains, counts)
            if cnt > 0
        ]
        return np.concatenate(parts, axis=1)            # (n_test, m, d)
