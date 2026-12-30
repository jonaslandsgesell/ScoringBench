"""Explanatory figures for the tail track README.

  python -m scoringbench.univariate.tail.figures
Writes how_it_works.png, scoring_rules.png and crts_tail_weight.png next to this file's README.
"""

from pathlib import Path

import matplotlib
import numpy as np
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from . import config as tcfg  # noqa: E402
from .runner import load_tail_dataset  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
INK, MUTE, RULE = "#191919", "#666666", "#d9d9d9"
CTX, TEST, ACCENT = "#0984e3", "#191919", "#f47230"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": RULE,
                     "axes.spines.top": False, "axes.spines.right": False})


def box(ax, x, y, w, h, text, fc, ec=None, fs=9.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.015",
                                fc=fc, ec=ec or fc, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK)


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, color=MUTE, lw=1.2))


def design_panel(ax):
    ax.set_xlim(-0.01, 1.02)
    ax.set_ylim(0, 1)
    ax.axis("off")
    box(ax, 0.0, 0.83, 1.0, 0.1, "one dataset (all rows, permuted once with the seed)", "#eeeeee")
    box(ax, 0.0, 0.62, 0.38, 0.12, f"test set: {tcfg.N_TEST:,} fixed rows\n(never seen by any model)".replace(",", " "),
        "#e3e3e3")
    box(ax, 0.42, 0.62, 0.58, 0.12, "pool: all other rows", "#d6eaf8")
    arrow(ax, (0.19, 0.83), (0.19, 0.74))
    arrow(ax, (0.71, 0.83), (0.71, 0.74))
    for k, n in enumerate(["n = 500", "n = 1 000", "n = 10 000"]):
        x = 0.42 + k * 0.2
        for j in range(3):
            box(ax, x + 0.012 * j, 0.40 - 0.022 * j, 0.16, 0.1, "" if j < 2 else f"{n}\n{tcfg.N_RESAMPLES} resamples",
                "#ffffff", ec=CTX, fs=8.5)
        arrow(ax, (0.71, 0.62), (x + 0.1, 0.505))
    ax.text(0.71, 0.555, "--context_size n: sample n training rows", ha="center", fontsize=8.5, color=MUTE,
            bbox=dict(fc="white", ec="none", pad=1))
    box(ax, 0.42, 0.08, 0.58, 0.16, "thresholds from the training rows only:\nu = q0.99(y_train),  u = max(y_train),\n"
        "u(x) = q0.95 gradient boosting fitted to them", "#d6eaf8", fs=8.5)
    arrow(ax, (0.71, 0.33), (0.71, 0.24))
    box(ax, 0.0, 0.08, 0.38, 0.4, "every model (a ScoringBench\nwrapper) fits on the n rows,\n"
        "predicts a distribution\nfor every test row\n\nscored on ALL test rows,\nnever only on y > u", "#fdebd0", fs=9)
    arrow(ax, (0.42, 0.40), (0.38, 0.33))
    arrow(ax, (0.42, 0.16), (0.38, 0.16))
    ax.set_title("1. Design: small training sets, one large fixed test set", loc="left", fontsize=11.5,
                 fontweight="bold", color=INK)


def data_panel(ax, d="allstate_claims_severity", n=500, seed=42):
    ds = next(x for x in tcfg.DATASETS if x["name"] == d)
    _, y = load_tail_dataset(ds)
    y = y.to_numpy(dtype=float)
    perm = np.random.default_rng(seed).permutation(len(y))
    test, pool = perm[:tcfg.N_TEST], perm[tcfg.N_TEST:]
    y_te = y[test]
    y_ctx = y[np.random.default_rng([seed, n, 0]).choice(pool, n, replace=False)]
    grid = np.geomspace(np.quantile(y_te, 0.5), y_te.max() * 1.5, 120)
    # pointwise 90% band of the survival curve of a random n-row sample: n S_n(y) ~ Binomial(n, S(y)),
    # with S taken from the test rows
    S = np.array([np.mean(y_te > g) for g in grid])
    lo, hi = stats.binom.ppf(0.05, n, S) / n, stats.binom.ppf(0.95, n, S) / n
    ax.fill_between(grid, np.maximum(lo, 1e-5), hi, color=CTX, alpha=0.13, lw=0, step="post",
                    label=f"90% band for any random {n}-row sample")
    ax.axhline(1 / n, color=CTX, lw=0.8, ls=(0, (1, 2)))
    ax.text(grid[1], 1 / n * 1.15, f"1/n: a {n}-row sample curve is 0 or above this line", fontsize=8, color=CTX)
    for yy, c, lab, lw in ((np.sort(y_ctx), CTX, f"training rows: {n}", 2.6),
                           (np.sort(y_te), TEST, f"test rows: {tcfg.N_TEST}", 1.3)):
        ax.step(yy, 1 - np.arange(1, len(yy) + 1) / (len(yy) + 1), where="post", color=c, lw=lw, label=lab)
    u99, umax = np.quantile(y_ctx, 0.99), y_ctx.max()
    for u, t in ((u99, "u = q0.99(y_train)"), (umax, "u = max(y_train)")):
        ax.axvline(u, color=MUTE, lw=1, ls=":")
        ax.text(u * 1.03, 1.3e-5, t, rotation=90, va="bottom", fontsize=8.5, color=MUTE)
    ax.axvspan(umax, grid[-1], color=ACCENT, alpha=0.06, lw=0)
    ax.text(umax * 1.04, 0.35, "beyond the\ntraining max", va="top", fontsize=8.5, color=INK)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 0.6)
    ax.set_xlim(grid[0], grid[-1])
    ax.set_xlabel("y (Allstate claim severity)")
    ax.set_ylabel("P(Y > y)")
    ax.grid(True, color=RULE, lw=0.5)
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    ax.set_title(f"2. Example: one resample (n = {n}); {int((y_te > umax).sum())} test rows lie above the training max",
                 loc="left", fontsize=11.5, fontweight="bold", color=INK)


def fig_design():
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.6), gridspec_kw=dict(width_ratios=[1, 1.05]))
    fig.subplots_adjust(left=0.02, right=0.99, top=0.8, bottom=0.09, wspace=0.12)
    design_panel(axes[0])
    data_panel(axes[1])
    fig.text(0.02, 0.95, "How the tail track works: few training rows, many test rows, tail events beyond the training range",
             fontsize=15, fontweight="bold", color=INK)
    fig.text(0.02, 0.91, "Right: survival curves. The training curve ends at its max; the test curve goes on to 1/50 000. "
             "The blue band shows how much the survival curve of a random n-row sample varies.", fontsize=9.5, color=MUTE)
    fig.text(0.02, 0.885, "Below about 1/n a sample says almost nothing. A model must put the right mass past its "
             "training data, and the 50 000 test rows check it.", fontsize=9.5, color=MUTE)
    fig.savefig(OUT / "how_it_works.png", dpi=170, facecolor="white")


def fig_scores():
    F = stats.lognorm(s=0.6, scale=1.0)
    u, y_obs = F.ppf(0.9), F.ppf(0.985)
    z = np.linspace(0, F.ppf(0.9995), 600)
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.4))
    fig.subplots_adjust(left=0.04, right=0.99, top=0.76, bottom=0.33, wspace=0.18)

    ax = axes[0]
    zz = np.linspace(u, z[-1], 400)
    ax.plot(z, F.cdf(z), color=INK, lw=1.6, label="predicted CDF F")
    ax.step([0, y_obs, z[-1]], [0, 1, 1], where="post", color=CTX, lw=1.6, label="observation 1{y ≤ z}")
    ax.fill_between(zz, F.cdf(zz), (zz >= y_obs).astype(float), color=ACCENT, alpha=0.35, lw=0,
                    label="(F(z) − 1{y ≤ z})², z > u")
    ax.axvspan(0, u, color="#eeeeee", lw=0)
    ax.text(u * 0.5, 0.9, "weight 0\nbelow u", ha="center", fontsize=8.5, color=MUTE)
    ax.axvline(u, color=MUTE, ls=":", lw=1)
    ax.legend(frameon=False, fontsize=8.5, loc="center right")
    ax.set_title("Threshold-weighted CRPS (twcrps_*)", loc="left", fontsize=11.5, fontweight="bold")
    ax.text(0, -0.2, "twCRPS = ∫ (F(z) − 1{y ≤ z})² 1{z > u} dz\n"
            "= CRPS of max(Y, u) at max(y, u)\n"
            "All weight above u. In units of y:\nrewards the right size of extremes.",
            transform=ax.transAxes, va="top", fontsize=8.3, family="DejaVu Sans Mono", color=INK)

    ax = axes[1]
    v = F.ppf(0.95)
    es = F.expect(lambda t: t, lb=v) / 0.05
    ax.plot(z, F.pdf(z), color=INK, lw=1.6)
    ax.fill_between(z[z > v], F.pdf(z[z > v]), color=ACCENT, alpha=0.35, lw=0)
    for x, t in ((v, "VaR = q_τ"), (es, "ES = E[Y | Y > VaR]")):
        ax.axvline(x, color=INK, lw=1.2, ls="--" if x == es else "-")
        ax.text(x * 1.02, F.pdf(u) * 2.2, t, rotation=90, va="bottom", fontsize=8.5)
    ax.text(es * 1.08, F.pdf(v) * 1.2, "shaded: 1 − τ of the mass\n(drawn at τ = 0.95)", fontsize=8.5, color=INK)
    ax.set_title("FZ0 score for (VaR, ES) (fz0)", loc="left", fontsize=11.5, fontweight="bold")
    ax.text(0, -0.2, "FZ0 = 1{y > v}(y − v) / ((1 − τ) e) + v/e + log e − 1\n"
            "v = VaR_τ, e = ES_τ (on y + c > 0),  τ = 0.99\n"
            "Scores two numbers, not a density.\nES alone is not elicitable;\n(VaR, ES) jointly is.",
            transform=ax.transAxes, va="top", fontsize=8.3, family="DejaVu Sans Mono", color=INK)
    for ax in axes:
        ax.set_yticks([])
        ax.set_xticks([])
        ax.set_xlabel("y")
        ax.spines["left"].set_visible(False)
    fig.text(0.04, 0.93, "The two tail scores: both proper, both computed on every test row",
             fontsize=15, fontweight="bold", color=INK)
    fig.text(0.04, 0.875, "Illustrated for one predictive distribution, a threshold u and an observation y (▼). "
             "Lower is better for both.\nScoring only the rows with y > u would be improper (forecaster's dilemma).",
             fontsize=9.5, color=MUTE)
    fig.savefig(OUT / "scoring_rules.png", dpi=170, facecolor="white")


def _tsallis_part(g, p, a):
    """One outcome's term of the binary Tsallis divergence d_a(g, p); stable for g ~ p and for p = 0."""
    g, p = np.broadcast_arrays(np.asarray(g, float), np.asarray(p, float))
    out = g ** a / (a * (a - 1))  # the p = 0 limit
    m = p > 0
    d = g[m] / p[m] - 1
    f = np.where(np.abs(d) < 1e-4, a * (a - 1) / 2 * d**2 * (1 + (a - 2) * d / 3),
                 np.expm1(a * np.log1p(d)) - a * d)
    out[m] = p[m] ** a * f / (a * (a - 1))
    return out


def expected_excess(G, SG, F, SF, z, a):
    """Expected CRTS_a(F) - CRTS_a(G) under Y ~ G: the integral over z of d_a(G(z), F(z)); a = 2 gives CRPS."""
    return np.sum((_tsallis_part(G, F, a) + _tsallis_part(SG, SF, a)) * np.gradient(z))


def fig_crts():
    nu, shift, level = 3.0, 0.3, 0.99
    pos = np.concatenate([np.linspace(0, 10, 20001)[1:], np.geomspace(10, 2e5, 20000)[1:]])
    z = np.concatenate([-pos[::-1], [0.0], pos])
    G, SG = stats.t.cdf(z, nu), stats.t.sf(z, nu)
    u, Su = stats.t.ppf(level, nu), 1 - level

    def tail(k):  # equal to G up to u; above u the excess survival is (S_G / S_u)^k
        SF = np.where(z > u, Su * (SG / Su) ** k, SG)
        return 1 - SF, SF

    forecasts = {"body error:\nshifted by 0.3": ((stats.t.cdf(z - shift, nu), stats.t.sf(z - shift, nu)), CTX),
                 "tail too light\nabove q0.99": (tail(2.0), ACCENT),
                 "tail too heavy\nabove q0.99": (tail(0.6), "#00b894")}
    cost = {a: np.array([expected_excess(G, SG, *f, z, a) for f, _ in forecasts.values()]) for a in (2.0, 1.01)}

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    fig.subplots_adjust(left=0.05, right=0.99, top=0.74, bottom=0.2, wspace=0.28)
    names = list(forecasts)

    ax = axes[0]
    b = (z > -5) & (z < 5)
    ax.plot(z[b], G[b], color=INK, lw=1.8, label="truth: Student t, ν = 3")
    ax.plot(z[b], forecasts[names[0]][0][0][b], color=CTX, lw=1.6, ls="--", label="body error: shifted by 0.3")
    ax.set(xlabel="y", ylabel="P(Y ≤ y)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("a. An error in the body", loc="left", fontsize=11.5, fontweight="bold")

    ax = axes[1]
    t = z > 0.5
    ax.loglog(z[t], SG[t], color=INK, lw=1.8, label="truth")
    for n in names[1:]:
        (_, SF), c = forecasts[n]
        ax.loglog(z[t], SF[t], color=c, lw=1.6, ls="--", label=n.replace("\n", " "))
    ax.axvline(u, color=MUTE, ls=":", lw=1)
    ax.text(u * 1.15, 0.25, "q0.99", color=MUTE, fontsize=8.5)
    ax.set(xlabel="y (log scale)", ylabel="P(Y > y) (log scale)", ylim=(1e-12, 1), xlim=(0.5, 2e5))
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.set_title("b. Errors in the tail only", loc="left", fontsize=11.5, fontweight="bold")

    ax = axes[2]
    x = np.arange(3)
    for off, a, lab, alpha in ((-0.2, 2.0, "CRPS", 0.4), (0.2, 1.01, "CRTS α = 1.01", 1.0)):
        r = cost[a] / cost[a][0]
        ax.bar(x + off, r, 0.38, color=[forecasts[n][1] for n in names], alpha=alpha, edgecolor="white")
        for i in range(3):
            ax.text(x[i] + off, r[i] * 1.15, f"{r[i]:.2g}", ha="center", va="bottom", fontsize=8.5)
        ax.bar(0, 0, color=MUTE, alpha=alpha, label=lab)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.set_yscale("log")
    ax.set_ylim(3e-4, 10)
    ax.axhline(1, color=MUTE, lw=0.8)
    ax.set_xticks(x, names, fontsize=8.5)
    ax.set_ylabel("expected penalty / penalty of the body error")
    ax.set_title("c. What each score charges", loc="left", fontsize=11.5, fontweight="bold")

    light, heavy = cost[2.0][1:] / cost[2.0][0], cost[1.01][1:] / cost[1.01][0]
    fig.text(0.05, 0.93, "CRTS at α = 1.01 weights tail errors far more than CRPS", fontsize=15, fontweight="bold",
             color=INK)
    fig.text(0.05, 0.85, "Expected penalties for a known truth, computed exactly. Pale bars: CRPS (CRTS at α = 2); "
             "solid bars: CRTS at α = 1.01. Each score is scaled so the body error costs 1.\n"
             f"CRPS charges the tail errors {light[0]:.2g} and {light[1]:.2g} times the body error; CRTS charges "
             f"{heavy[0]:.3g} and {heavy[1]:.3g} times. CRPS is quadratic in a CDF error ε, CRTS about linear, "
             "so small tail probabilities still count.", fontsize=9.5, color=MUTE)
    fig.savefig(OUT / "crts_tail_weight.png", dpi=170, facecolor="white")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    fig_design()
    fig_scores()
    fig_crts()
