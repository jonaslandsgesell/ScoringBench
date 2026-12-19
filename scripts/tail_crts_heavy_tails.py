"""CRTS and very heavy tails: the figure at the end of the tail track README.

  python scripts/tail_crts_heavy_tails.py

Simulates a Pareto(a) truth, compares a wrong model (the truth scaled by 1.3) with the true one by the running
mean of the per-row CRTS gap (alpha = 1.01, exact per-row integrals), computes the exact expected gaps, and scores
one outcome with the production compute_crts on grids of growing width. Writes
scoringbench/univariate/tail/figures/crts_heavy_tails.png. Takes a few minutes.
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scoringbench.univariate.metrics import compute_crts  # noqa: E402

torch.set_default_dtype(torch.float64)
OUT = Path(__file__).resolve().parents[1] / "scoringbench/univariate/tail/figures/crts_heavy_tails.png"
INK, MUTE, RULE = "#191919", "#666666", "#d9d9d9"
OK, SLOW, BAD = "#00b894", "#f2a600", "#e5484d"
TRUE_C, WRONG_C = "#191919", "#f47230"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": RULE,
                     "axes.spines.top": False, "axes.spines.right": False})
ALPHA, SCALE, N, SEEDS = 1.01, 1.3, 10**6, range(5)


def _A(L, al):
    """expm1(al*L)/al - expm1((al-1)*L)/(al-1), stable for small |L|."""
    direct = np.expm1(al * L) / al - np.expm1((al - 1) * L) / (al - 1)
    series = L**2 / 2 + L**3 * (al**2 - (al - 1) ** 2) / 6 + L**4 * (al**3 - (al - 1) ** 3) / 24
    return np.where(np.abs(L) < 1e-3, series, direct)


def s1(eps, al):
    """s_alpha(p, 1) with eps = 1 - p."""
    eps = np.clip(eps, 0.0, 1.0)
    with np.errstate(divide="ignore"):
        L = np.log1p(-np.minimum(eps, 1 - 1e-300))
    out = _A(L, al) + eps**al / al
    return np.where(eps >= 1.0, 1.0 / (al - 1), out)


def s0(eps, al):
    """s_alpha(p, 0) with eps = 1 - p."""
    eps = np.clip(eps, 0.0, 1.0)
    with np.errstate(divide="ignore"):
        L = np.log1p(-np.minimum(eps, 1 - 1e-300))
        lne = np.log(np.maximum(eps, 1e-300))
    out = np.expm1(al * L) / al - np.expm1((al - 1) * lne) / (al - 1) + eps**al / al
    return np.where(eps >= 1.0, 0.0, out)


def tail_power(coef, p, T):
    """Integral of coef * t^-p over [T, inf)."""
    if coef == 0:
        return 0.0
    if p <= 1:
        return np.sign(coef) * np.inf
    return coef * T ** (1 - p) / (p - 1)


class Pareto:
    def __init__(self, a, xm=1.0):
        self.a, self.xm = a, xm

    def eps(self, t):
        return np.where(t < self.xm, 1.0, (np.maximum(t, self.xm) / self.xm) ** (-self.a))

    def sample(self, rng, n):
        return self.xm * rng.random(n) ** (-1.0 / self.a)

    def tail_terms(self):
        """eps(t) = c * t^-a for t >= xm."""
        return self.xm**self.a, self.a


def make_grid(umax, du=2e-3, edges=(0.0,)):
    """Uniform grid in u = ln t, refined geometrically right after each support edge."""
    u = [np.arange(0.0, umax + du, du)]
    for e in edges:
        u.append(e + np.logspace(-16, np.log10(du), 300))
        u.append([e])
    u = np.unique(np.concatenate(u))
    return u, np.exp(u)


def cumtrapz(f, u):
    out = np.zeros_like(f)
    out[1:] = np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(u))
    return out


def realized_diff(F, G, y, al, umax):
    """S(F, y) - S(G, y); right tail of the difference handled analytically."""
    u, t = make_grid(umax, edges=(0.0, np.log(F.xm), np.log(G.xm)))
    eF, eG = F.eps(t), G.eps(t)
    D0 = cumtrapz((s0(eF, al) - s0(eG, al)) * t, u)
    D1 = cumtrapz((s1(eF, al) - s1(eG, al)) * t, u)
    T = t[-1]
    (cF, aF), (cG, aG) = F.tail_terms(), G.tail_terms()
    terms = {}
    for c, p in [(cF**2 / 2, 2 * aF), (-(cG**2) / 2, 2 * aG), (cF**al / al, aF * al), (-(cG**al) / al, aG * al)]:
        terms[round(p, 12)] = terms.get(round(p, 12), 0.0) + c
    tail = sum(tail_power(c, p, T) for p, c in terms.items() if abs(c) > 1e-14)
    uy = np.log(y)
    assert uy.max() <= umax
    return np.interp(uy, u, D0) + (D1[-1] + tail - np.interp(uy, u, D1))


def phi_d(d, al):
    """phi(1+d), phi(r)=r^al/al - r^(al-1)/(al-1) + 1/(al(al-1))."""
    r=1+d
    direct = r**al/al - r**(al-1)/(al-1) + 1/(al*(al-1))
    return np.where(np.abs(d)<1e-4, d**2/2 + (al-2)*d**3/3, direct)


def d_over_z(x, z, al):
    """Bregman d(F,G)/z with x=1-F, z=1-G: z^al phi(x/z) + (1-z)^al phi((1-x)/(1-z))."""
    return z**(al-1)*phi_d(x/z-1, al) + (1-z)**al*phi_d((z-x)/(1-z), al)/z


def expected_gap(a, al, xm):
    """E S(F) - E S(G) for G = Pareto(a), F = Pareto(a) scaled by xm: the integral of the Bregman divergence.

    Integrated in u = ln t, where the integrand is d/z * z * t = d/z * exp((1 - a) u). Past u = 600/a it is
    exp(-(a al - 1) u) times a constant (up to O(z^2)), so the rest is added in closed form.
    """
    umax = 600 / a
    u = np.unique(np.concatenate([np.arange(1e-9, umax, 1e-3), np.log(xm) + np.logspace(-12, -3, 300)]))
    x = np.minimum(1.0, np.exp(-a * (u - np.log(xm))))
    f = d_over_z(x, np.exp(-a * u), al) * np.exp((1 - a) * u)
    return float(cumtrapz(f, u)[-1] + f[-1] / (a * al - 1))


def running_gaps(a):
    """Running mean of S(wrong, y) - S(true, y) over n = 1e2 .. 1e6 test rows, for each seed."""
    true, wrong = Pareto(a), Pareto(a, SCALE)
    out = []
    for sd in SEEDS:
        y = true.sample(np.random.default_rng(sd), N)
        d = realized_diff(wrong, true, y, ALPHA, np.log(y.max()) + 0.5)
        out.append(np.cumsum(d)[ck - 1] / ck)
    return out


def prod_score(b, al, y, T, nb=60000):
    """Production compute_crts of a Pareto(b) forecast cut at the grid end T, at outcome y."""
    edges = torch.logspace(0, np.log10(T), nb + 1)
    cdf = 1 - edges[1:] ** (-b)
    yt = torch.tensor([y])
    yb = torch.searchsorted(edges, yt, right=True) - 1
    return compute_crts(cdf[None, :], edges, yt, yb, True, alphas=[al])[f"crts_alpha_{al}"]


ck = np.unique(np.logspace(2, 6, 41).astype(int))
res = {a: running_gaps(a) for a in (3.0, 1.0)}
exact = {a: expected_gap(a, ALPHA, SCALE) for a in (3.0, 1.0)}
print("exact expected gaps:", exact)


fig = plt.figure(figsize=(15, 15))
gs = fig.add_gridspec(3, 3, height_ratios=[1, 0.62, 1], hspace=0.55, wspace=0.28,
                      left=0.06, right=0.98, top=0.89, bottom=0.09)

# a, b. intuition: what a tail index looks like
TAILS = [(3.0, "#84b9f3"), (1.5, "#338ced"), (1.0, "#1757ac"), (0.8, "#0e3d7e")]
ax = fig.add_subplot(gs[0, :2])
y = np.logspace(0, 6, 400)
ax.loglog(y, np.exp(-(y - 1)), color=MUTE, lw=1.6, ls="--")
ax.text(32, 1e-11, "light tail (exponential):\nbends down, extremes are rare", color=MUTE, fontsize=9)
for a, c in TAILS:
    ax.loglog(y, y ** -a, color=c, lw=2)
    xe = min(y[-1], 1e-12 ** (-1 / a) / 1.6)  # label where the line leaves the panel
    ax.text(xe * 1.15, xe ** -a, f"a = {a:g}", color=c, va="center", fontsize=10, fontweight="bold")
ax.set_xlim(1, 2e7)
ax.set_ylim(1e-12, 1.5)
ax.set_xlabel("y (log scale)")
ax.set_ylabel("P(Y > y) (log scale)")
ax.set_title("a. A power-law tail is a straight line on log-log axes; its slope is −a", loc="left",
             fontsize=12, fontweight="bold")
ax.text(0.0, -0.17, "P(Y > y) = y^(−a). With a = 3, a value 10× larger is 1000× rarer; with a = 0.8 it is only "
        "6× rarer,\nso huge values keep appearing. For a ≤ 1 even the mean of Y is infinite.",
        transform=ax.transAxes, va="top", fontsize=9, color=MUTE)

ax = fig.add_subplot(gs[0, 2])
n = np.logspace(1, 7, 200)
for a, c in TAILS:
    m = (-np.expm1(np.log(0.5) / n)) ** (-1 / a)  # median of the largest of n draws
    ax.loglog(n, m, color=c, lw=2, label=f"a = {a:g}")
    m50 = (-np.expm1(np.log(0.5) / 5e4)) ** (-1 / a)
    ax.plot(5e4, m50, "o", color=c, ms=5)
    ax.text(5e4 * 1.4, m50, f"{m50:,.0f}", color=c, va="center", fontsize=9)
ax.axvline(5e4, color=MUTE, lw=0.8, ls=":")
ax.text(5e4 / 1.3, 3e8, "50 000\ntest rows", color=MUTE, fontsize=8.5, ha="right", va="top")
ax.set_xlabel("number of draws n")
ax.set_ylabel("typical largest value (median)")
ax.legend(frameon=False, fontsize=9, loc="upper left")
ax.set_title("b. How far the largest value reaches", loc="left", fontsize=12, fontweight="bold")
ax.text(0.0, -0.17, "It grows like n^(1/a): slowly for a = 3,\nexplosively for a = 0.8.",
        transform=ax.transAxes, va="top", fontsize=9, color=MUTE)

# c. regime map
ax = fig.add_subplot(gs[1, :])
zones = {"CRPS (α = 2)": [(0.3, 0.5, BAD), (0.5, 2 / 3, SLOW), (2 / 3, 6, OK)],
         "CRTS, α = 1.01": [(0.3, 0.99, BAD), (0.99, 1.96, SLOW), (1.96, 6, OK)]}
for row, (name, segs) in enumerate(zones.items()):
    yb = 1 - row
    for lo, hi, c in segs:
        ax.add_patch(Rectangle((lo, yb - 0.32), hi - lo, 0.64, color=c, alpha=0.85, lw=0))
    ax.text(0.31, yb, name, ha="left", va="center", fontsize=10.5, fontweight="bold", color="white")
for x, lab, ha in ((0.8, "f", "right"), (1.0, "e", "left"), (3.0, "d", "center")):
    ax.axvline(x, color=INK, lw=1, ls=":")
    ax.text(x * (0.98 if ha == "right" else 1.02 if ha == "left" else 1), 1.45, f"panel {lab}: a = {x:g}",
            ha=ha, va="bottom", fontsize=9)
ax.set_xscale("log")
ax.set_xlim(0.3, 6)
ax.set_ylim(-0.5, 1.75)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xticks([0.5, 2 / 3, 1, 2, 3, 5], ["0.5", "2/3", "1", "2", "3", "5"])
ax.minorticks_off()
ax.set_xlabel("tail index a of the data:  P(Y > y) ~ y^(−a)   (smaller a = heavier tail)")
ax.set_title("c. When does comparing models by the mean score work?", loc="left", fontsize=12,
             fontweight="bold", pad=22)
for c, t in ((OK, "works: the mean score gap between two models settles"),
             (SLOW, "settles in theory, but a few extreme rows dominate it (infinite variance)"),
             (BAD, "breaks: the true model can score worse than a wrong one")):
    ax.plot([], [], "s", color=c, ms=10, label=t)
ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0.0, -0.32), ncol=3)


def gap_panel(ax, a, title, note):
    for r in res[a]:
        ax.plot(ck, r, color=WRONG_C, lw=1.2, alpha=0.8)
    exact_gap = exact[a]
    ax.axhline(exact_gap, color=INK, ls="--", lw=1.2)
    ax.text(1e6, exact_gap, f"true expected gap = {exact_gap:.3g}", ha="right", va="top", fontsize=9,
            bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.set_xscale("log")
    ax.set_xlabel("test rows n")
    ax.set_ylabel("mean of S(wrong) − S(true)")
    ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold")
    ax.text(0.0, -0.2, note, transform=ax.transAxes, va="top", fontsize=9, color=MUTE)


gap_panel(fig.add_subplot(gs[2, 0]), 3.0, "d. a = 3: the gap settles",
          "CRTS α = 1.01; wrong model = truth scaled by 1.3.\n5 random test sets: all reach the true gap.")
gap_panel(fig.add_subplot(gs[2, 1]), 1.0, "e. a = 1: the gap is far off",
          "Same models. After 10⁶ rows the mean is still ~4× the\ntrue gap: the rows that pull it down are too rare to see.")

ax = fig.add_subplot(gs[2, 2])
Ts = np.logspace(2, 12, 11)
for b, c, lab in ((0.8, TRUE_C, "true model, tail index 0.8"), (1.0, WRONG_C, "wrong model, lighter tail (1.0)")):
    ax.plot(Ts, [prod_score(b, 1.01, 5.0, T) for T in Ts], "o-", color=c, ms=4, lw=1.6, label=lab)
ax.set_xscale("log")
ax.set_xlabel("upper end of the score's grid")
ax.set_ylabel("CRTS α = 1.01 for one outcome y = 5")
ax.legend(frameon=False, fontsize=9, loc="upper left")
ax.set_title("f. a = 0.8: the true model loses", loc="left", fontsize=11.5, fontweight="bold")
ax.text(0.0, -0.2, "Production compute_crts. The true model's far tail is\ncharged on every row, so the wider "
        "the grid, the worse it looks.", transform=ax.transAxes, va="top", fontsize=9, color=MUTE)

fig.text(0.06, 0.965, "CRTS and very heavy tails: the tail sensitivity that helps also makes it fragile",
         fontsize=15, fontweight="bold", color=INK)
fig.text(0.06, 0.94, "Simulated data from a Pareto law with tail index a. A benchmark ranks models by the mean "
         "score gap over test rows.\nPanels a and b show what a tail index means; c to f show when that mean is trustworthy.", fontsize=10, color=MUTE)
fig.savefig(OUT, dpi=150, facecolor="white")
print(f"saved {OUT}")
