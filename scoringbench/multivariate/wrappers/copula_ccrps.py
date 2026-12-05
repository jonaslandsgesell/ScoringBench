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

    Parameters
    ----------
    vc : pyvinecopulib.Vinecop (not truncated)
    S : 0-based conditioning variables (non-empty), ``k`` the target variable.
    u_S : ``(n, |S|)`` conditioning PITs (columns in the order of ``S``).
    m : draws per row.

    Returns
    -------
    draws : ``(n, m)`` uniforms, weights : ``(n, m)`` (unnormalised, ≥ 0),
    weighted : bool — whether likelihood weighting was needed.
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
        return out[:, k].reshape(n, m), np.ones((n, m)), False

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
    logw = logw.reshape(n, m)
    w = np.exp(logw - logw.max(axis=1, keepdims=True))
    return V[:, k].reshape(n, m), w, True


def effective_sample_size(w: np.ndarray) -> np.ndarray:
    """Per-row Kish ESS ``1 / Σ ŵ²`` of ``(n, m)`` weights."""
    wn = w / w.sum(axis=1, keepdims=True)
    return 1.0 / (wn * wn).sum(axis=1)
