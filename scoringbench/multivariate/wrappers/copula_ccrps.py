"""Sample-based conditional CRPS (cCRPS) for the vine-copula wrapper.

The copula wrapper's predictive law is ``U ~ C`` (a fitted vine) and
``Y_k = F_k^{-1}(U_k | x)`` with continuous piecewise-linear conditional
marginals ``F_k``.  Its joint CDF is therefore ``C(F_1(y_1|x), ..., F_d(y_d|x))``
and, for a chain position with earlier targets ``S`` and current target ``k``,

    Y_k | (Y_S = y_S, x)  =  F_k^{-1}( U_k | U_S = u_S ),   u_S = F_S(y_S | x).

So a draw from the sequential conditional is a draw of ``U_k`` from the
*copula* conditional ``C_{k|S}(· | u_S)``, mapped through the marginal quantile.

Why sample-based
----------------
``C_{k|S}`` has a closed form (h-function recursion / Rosenblatt transform)
only when every prefix of the chain order is a sub-vine.  Any R-vine on ``d``
variables has just ``2^(d-1)`` such orders out of ``d!`` (4/6 at d=3, 8/24 at
d=4), so the chained wrapper's fixed orders are generally *not* all available
analytically.  Refitting a vine per order would change the model (simplified
vines are not closed under restructuring), so instead we sample the conditional:

* ``S`` admissible (a sampling-order tail, i.e. a sub-vine): exact conditional
  draws via ``Vinecop.sample_conditional`` with equal weights.
* otherwise: **likelihood weighting**.  The vine is reoriented (value-preserving)
  so the largest admissible ``A ⊆ S`` is drawn first and held fixed (a constant
  weight).  We then walk the sampling sequence: free variables are drawn from
  their exact conditional via the inverse Rosenblatt transform; each remaining
  ``s ∈ S`` is clamped to ``u_s`` and multiplies the importance weight by its
  conditional density given everything drawn before it (central difference of
  the Rosenblatt column).  The proposal density of the free variables cancels,
  so the normalised weights target ``p(u_R | u_S)`` exactly; the only bias is the
  ``O(1/m)`` self-normalisation bias.

The cCRPS term is the weighted *fair* CRPS of the mapped draws (equal weights
recover the standard ``m(m-1)`` fair estimator); the first chain coordinate is
the closed-form marginal CRPS.  Validated against closed-form Gaussian-copula
and rotated-Clayton conditionals in ``tests/multivariate/test_copula_ccrps.py``.
"""

from __future__ import annotations

import numpy as np
import torch

#: PIT clipping, matching the copula wrapper's sampling / pseudo-observation clip.
PIT_CLIP = 1e-6
#: Central-difference step for the conditional density of a clamped variable.
_FD_STEP = 1e-5


def _copy_vine(vc):
    import pyvinecopulib as pv

    return pv.Vinecop.from_json(vc.to_json())


def is_admissible(vc, cond: list[int]) -> bool:
    """Whether the 0-based variable set ``cond`` is a sampling-order tail of ``vc``."""
    if not cond:
        return True
    v2 = _copy_vine(vc)
    try:
        v2.reorient([int(c) + 1 for c in cond])
        return True
    except RuntimeError:
        return False


def _greedy_admissible_subset(vc, S: list[int]) -> list[int]:
    A: list[int] = []
    for s in S:
        if is_admissible(vc, A + [s]):
            A.append(s)
    return A


def weighted_fair_crps(x: np.ndarray, w: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-row fair CRPS of a weighted ensemble -> ``(n,)``.

    ``x, w`` are ``(n, m)`` draws and non-negative weights (normalised per row
    here), ``y`` is ``(n,)``.  Computes

        Σ_i w_i |x_i - y|  -  ½ Σ_{i≠j} w_i w_j |x_i - x_j| / (1 - Σ_i w_i²),

    the self-normalised importance-sampling analogue of the fair CRPS; with
    equal weights it is exactly the standard ``1/(2m(m-1))`` fair estimator.
    The pair sum is evaluated in ``O(m log m)`` via sorting.
    """
    xt = torch.as_tensor(np.asarray(x, dtype=np.float64))
    wt = torch.as_tensor(np.asarray(w, dtype=np.float64))
    wt = wt / wt.sum(dim=1, keepdim=True)
    yt = torch.as_tensor(np.asarray(y, dtype=np.float64)).reshape(-1, 1)
    term1 = (wt * (xt - yt).abs()).sum(dim=1)
    xs, idx = torch.sort(xt, dim=1)
    ws = torch.gather(wt, 1, idx)
    cum = torch.cumsum(ws, dim=1)
    # Σ_{i,j} w_i w_j |x_i - x_j| = 2 Σ_i w_i x_i (C_{i-1} - (1 - C_i))
    pair = 2.0 * (ws * xs * ((cum - ws) - (1.0 - cum))).sum(dim=1)
    denom = (1.0 - (wt * wt).sum(dim=1)).clamp_min(1e-12)
    return (term1 - 0.5 * pair / denom).numpy()


def conditional_uniform_draws(vc, S: list[int], k: int, u_S: np.ndarray, m: int,
                              rng: np.random.Generator, num_threads: int = 1):
    """Draws of ``U_k | U_S = u_S`` from the vine ``vc``.

    See :func:`_conditional_draws_logw`; the weights are returned on a linear
    scale, normalised so that each row's largest weight is 1.
    """
    draws, logw, weighted = _conditional_draws_logw(vc, S, k, u_S, m, rng, num_threads)
    return draws, np.exp(logw - logw.max(axis=1, keepdims=True)), weighted


def _conditional_draws_logw(vc, S: list[int], k: int, u_S: np.ndarray, m: int,
                            rng: np.random.Generator, num_threads: int = 1):
    """Draws of ``U_k | U_S = u_S`` with *unnormalised log*-weights.

    Log-weights of separate calls share one scale (the conditional density of
    the clamped variables), so batches can be pooled.

    Parameters
    ----------
    vc : pyvinecopulib.Vinecop (not truncated)
    S : 0-based conditioning variables (non-empty), ``k`` the target variable.
    u_S : ``(n, |S|)`` conditioning PITs (columns in the order of ``S``).
    m : draws per row.

    Returns
    -------
    draws : ``(n, m)`` uniforms, logw : ``(n, m)`` unnormalised log-weights
    (zeros on the exact path), weighted : bool — whether likelihood weighting
    was needed.
    """
    S = [int(s) for s in S]
    k = int(k)
    n, d = u_S.shape[0], int(vc.dim)
    u_S = np.clip(np.asarray(u_S, dtype=np.float64), PIT_CLIP, 1 - PIT_CLIP)
    N = n * int(m)
    seed = int(rng.integers(0, 2**31 - 1))

    if is_admissible(vc, S):
        u_cond = np.asfortranarray(np.repeat(u_S, m, axis=0))
        out = np.asarray(vc.sample_conditional(
            u_cond, conditioning_set=[s + 1 for s in S],
            num_threads=num_threads, seeds=[seed]))
        return out[:, k].reshape(n, m), np.zeros((n, m)), False

    A = _greedy_admissible_subset(vc, S)
    vc2 = _copy_vine(vc)
    vc2.reorient([a + 1 for a in A])
    seq = [int(o) - 1 for o in reversed(list(vc2.order))]   # sampling sequence
    if set(seq[:len(A)]) != set(A):
        raise RuntimeError("unexpected sampling sequence after vine reorientation")

    V = np.full((N, d), 0.5)          # later columns are placeholders (ignored)
    V[:, S] = np.repeat(u_S, m, axis=0)
    logw = np.zeros(N)
    todo = (set(S) | {k}) - set(A)
    sub_rng = np.random.default_rng(seed)
    for j in range(len(A), d):
        var = seq[j]
        if var in S:
            # Clamped: weight by its conditional density given the earlier
            # variables (Rosenblatt column `var` depends only on those).
            u = V[:, var].copy()
            lo = np.clip(u - _FD_STEP, 1e-12, 1 - 1e-12)
            hi = np.clip(u + _FD_STEP, 1e-12, 1 - 1e-12)
            V[:, var] = hi
            f_hi = np.asarray(vc2.rosenblatt(np.asfortranarray(V), num_threads=num_threads))[:, var]
            V[:, var] = lo
            f_lo = np.asarray(vc2.rosenblatt(np.asfortranarray(V), num_threads=num_threads))[:, var]
            V[:, var] = u
            logw += np.log(np.maximum((f_hi - f_lo) / (hi - lo), 1e-300))
        else:
            # Free: exact conditional draw given the earlier variables.
            W = np.clip(np.asarray(vc2.rosenblatt(np.asfortranarray(V), num_threads=num_threads)),
                        1e-12, 1 - 1e-12)
            W[:, var] = sub_rng.random(N)
            V[:, var] = np.asarray(vc2.inverse_rosenblatt(np.asfortranarray(W),
                                                         num_threads=num_threads))[:, var]
        todo.discard(var)
        if not todo:
            break
    return V[:, k].reshape(n, m), logw.reshape(n, m), True


def effective_sample_size(w: np.ndarray) -> np.ndarray:
    """Per-row Kish ESS ``1 / Σ ŵ²`` of ``(n, m)`` weights."""
    wn = w / w.sum(axis=1, keepdims=True)
    return 1.0 / (wn * wn).sum(axis=1)


def _ess_from_logw(logw: np.ndarray) -> np.ndarray:
    w = np.exp(logw - logw.max(axis=1, keepdims=True))
    return w.sum(axis=1) ** 2 / (w * w).sum(axis=1)


def conditional_crps_term(vc, S: list[int], k: int, u_S: np.ndarray, y: np.ndarray,
                          quantile, m: int, rng: np.random.Generator, *,
                          num_threads: int = 1, min_ess: float | None = None,
                          batch: int = 500, max_draws: int = 40_000):
    """cCRPS term ``CRPS(Y_k | U_S = u_S, y_k)`` per row, with adaptive top-up.

    ``quantile(rows, U)`` maps ``(len(rows), M)`` uniforms of the given row
    indices to target values (the marginal quantile function).  Rows on the
    exact path are unbiased with ``m`` draws and are never topped up.  On the
    likelihood-weighted path, rows whose effective sample size is below
    ``min_ess`` get ``batch`` more draws at a time (pooled with the earlier
    ones) until the ESS reaches ``min_ess`` or ``max_draws`` is hit.  This is
    the importance-sampling analogue of the R-hat top-up of the joint draws:
    the self-normalisation bias is ``O(1/ESS)``, so a floor on the ESS bounds it.

    Returns ``(crps (n,), info)``; ``info`` has ``weighted``, ``topped_up``
    (rows), ``cap_hits`` (rows still below ``min_ess`` at ``max_draws``),
    ``max_draws_used`` and ``min_ess`` (smallest final ESS over rows).
    """
    y = np.asarray(y, dtype=np.float64)
    n = len(y)
    draws, logw, weighted = _conditional_draws_logw(vc, S, k, u_S, m, rng, num_threads)
    info = {"weighted": weighted, "topped_up": 0, "cap_hits": 0, "max_draws_used": m,
            "min_ess": float(m)}

    def score(rows, D, L):
        return weighted_fair_crps(quantile(rows, D), np.exp(L - L.max(axis=1, keepdims=True)), y[rows])

    if not weighted:
        return score(np.arange(n), draws, logw), info
    ess = _ess_from_logw(logw)
    crps = np.empty(n)
    low = ess < min_ess if min_ess else np.zeros(n, dtype=bool)
    ok = np.flatnonzero(~low)
    if ok.size:
        crps[ok] = score(ok, draws[ok], logw[ok])
    active = np.flatnonzero(low)
    info["topped_up"] = int(active.size)
    D, L, used = draws[active], logw[active], m
    final_ess = list(ess[ok])
    while active.size:
        if used + batch > max_draws:
            break
        d2, l2, _ = _conditional_draws_logw(vc, S, k, u_S[active], batch, rng, num_threads)
        D, L, used = np.hstack([D, d2]), np.hstack([L, l2]), used + batch
        e = _ess_from_logw(L)
        done = e >= min_ess
        if done.any():
            rows = active[done]
            crps[rows] = score(rows, D[done], L[done])
            final_ess += list(e[done])
            active, D, L = active[~done], D[~done], L[~done]
    if active.size:                                   # cap reached without the ESS target
        crps[active] = score(active, D, L)
        final_ess += list(_ess_from_logw(L))
        info["cap_hits"] = int(active.size)
    info["max_draws_used"] = int(used)
    info["min_ess"] = float(np.min(final_ess))
    return crps, info
