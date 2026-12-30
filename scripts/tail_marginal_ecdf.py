"""Tail track: 1 - ECDF of the test targets against 1 - ECDF of one predicted sample per test row.

If a model is marginally calibrated, the sampled values have the law of the test targets and the two
curves agree up to sampling noise. The plot marks the test tail regions (1 in 100, 1 in 1 000,
1 in 10 000) with their test-row counts, and a pointwise 95% Clopper-Pearson band of the test curve.

  # per dataset, on a GPU node: fit every model on draw 0, save one sample per test row
  python scripts/tail_marginal_ecdf.py sample --dataset_index 0 --output_dir output/output_tail_conditional_univariate_d1_n1000
  # locally: figures/marginal_ecdf.png ((y - median)^(1/3) axis) and figures/marginal_ecdf_linear.png
  python scripts/tail_marginal_ecdf.py plot --output_dir output/output_tail_conditional_univariate_d1_n1000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scoringbench.univariate.tail import config as tcfg  # noqa: E402
from scoringbench.univariate.tail.metrics import _grid  # noqa: E402

COLORS = {"tabpfn_v4_api": "#f47230", "tabpfn_v3_5": "#0984e3", "kumo_tabular_large": "#7b4fd6",
          "causilo_v1_5": "#00a88f", "tabiclv2": "#b8860b", "catboost_quantile": "#8c8c8c",
          "ngboost_gaussian": "#d6336c"}
BANDS = ["test rows between 1 in 100 and 1 in 1 000", "between 1 in 1 000 and 1 in 10 000",
         "rarer than 1 in 10 000"]


def sample_rows(edges, probas, rng: np.random.Generator) -> np.ndarray:
    """One draw per row from the piecewise-linear CDF of a native grid (inverse-CDF sampling)."""
    e, c = _grid(edges, probas)
    v = rng.random(len(c))
    j = np.clip((c <= v[:, None]).sum(axis=1) - 1, 0, c.shape[1] - 2)
    rows = np.arange(len(c))
    ca, cb, a, b = c[rows, j], c[rows, j + 1], e[rows, j], e[rows, j + 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(cb > ca, (v - ca) / (cb - ca), 0.0)
    return a + frac * (b - a)


def sample(ds: dict, models: list[str], out: Path, seed: int) -> None:
    from run_bench_regression import MODELS
    from scoringbench.univariate.cv import run_fold
    from scoringbench.univariate.tail.runner import load_tail_dataset

    X, y = load_tail_dataset(ds)
    y_np = y.to_numpy(dtype=float)
    perm = np.random.default_rng(seed).permutation(len(y))   # the runner's test rows and draw 0
    test, pool = perm[:tcfg.N_TEST], perm[tcfg.N_TEST:]
    ctx = np.random.default_rng([seed, tcfg.CONTEXT_SIZE, 0]).choice(pool, tcfg.CONTEXT_SIZE, replace=False)
    X_te, y_te = X.iloc[test].reset_index(drop=True), y_np[test]
    X_ctx, y_ctx = X.iloc[ctx].reset_index(drop=True), y_np[ctx]
    d = out / "marginal" / ds["name"]
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "_test.npy", y_te)
    for m in models:
        if (d / f"{m}.npy").exists():
            continue

        def evaluate(model, X_test, y_test, m=m):
            nat = model.predict_distribution(X_test).native
            np.save(d / f"{m}.npy", sample_rows(nat.bin_edges, nat.probas, np.random.default_rng(seed)))
            return {}, 0.0
        run_fold(X_ctx, X_te, pd.Series(y_ctx), pd.Series(y_te), {m: MODELS[m]}, seed, evaluate=evaluate)


def survival(v: np.ndarray, lo: float):
    v = np.sort(v)
    s = 1 - np.arange(1, len(v) + 1) / len(v)
    k = v >= lo
    return v[k], s[k]


def survival_band(y: np.ndarray, lo: float, right: float, level: float = 0.95):
    """Pointwise Clopper-Pearson band for P(Y > x) from the k of n rows above x, on x from lo to right."""
    v = np.sort(y)
    n = len(v)
    x = np.append(np.unique(v[v >= lo]), right)
    k = n - np.searchsorted(v, x, side="right")
    a = (1 - level) / 2
    lower = np.where(k > 0, stats.beta.ppf(a, np.maximum(k, 1), n - k + 1), 0.0)
    upper = np.where(k < n, stats.beta.ppf(1 - a, k + 1, np.maximum(n - k, 1)), 1.0)
    return x, np.maximum(lower, 1e-12), upper


def plot(out: Path, power: float, start: float, name: str, axis_note: str) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    import matplotlib.transforms

    names = [ds["name"] for ds in tcfg.DATASETS if (out / "marginal" / ds["name"] / "_test.npy").exists()]
    if not names:
        raise FileNotFoundError(f"no samples under {out / 'marginal'}; run the sample mode first")
    fig, axes = plt.subplots(3, 3, figsize=(17, 13))
    for ax, ds in zip(axes.flat, names):
        d = out / "marginal" / ds
        y_te = np.load(d / "_test.npy")
        lo = np.quantile(y_te, start)
        for m, col in COLORS.items():
            if (d / f"{m}.npy").exists():
                ax.step(*survival(np.load(d / f"{m}.npy"), lo), where="post", color=col, lw=1.3, label=m)
        ax.step(*survival(y_te, lo), where="post", color="#191919", lw=2.2, label="test rows")
        fwd = lambda x, lo=lo: np.clip(np.asarray(x, dtype=float) - lo, 0, None) ** power  # noqa: E731
        inv = lambda t, lo=lo: lo + np.clip(np.asarray(t, dtype=float), 0, None) ** (1 / power)  # noqa: E731
        ax.set_xscale("function", functions=(fwd, inv))
        ax.set_yscale("log")
        ax.set_ylim(0.5 / len(y_te), 1 - start + 0.1)
        ax.set_xlim(left=lo)
        right = ax.get_xlim()[1]
        x, lo_b, hi_b = survival_band(y_te, lo, right)
        ax.fill_between(x, lo_b, hi_b, step="post", color="#2f9e44", alpha=0.3, lw=0,
                        label="95% band of the test 1 − ECDF")
        u = np.quantile(y_te, [0.99, 0.999, 0.9999]).tolist() + [right]
        for (a, b), alpha, lab in zip(zip(u[:-1], u[1:]), (0.06, 0.12, 0.19), BANDS):
            ax.axvspan(a, b, color="#7f7f7f", alpha=alpha, lw=0, label=lab)
        ax.set_xlim(right=right)
        tr = matplotlib.transforms.blended_transform_factory(ax.transData, ax.transAxes)
        for (a, b), h in zip(zip(u[:-1], u[1:]), (0.93, 0.83, 0.73)):
            c = int(((y_te > a) & (y_te <= b)).sum())
            ax.annotate("", xy=(a, h), xytext=(b, h), xycoords=tr, textcoords=tr,
                        arrowprops=dict(arrowstyle="<|-|>", color="#333333", lw=1.1, shrinkA=0, shrinkB=0,
                                        mutation_scale=9))
            ax.text(inv((fwd(a) + fwd(b)) / 2), h + 0.012, f"{c:,} row" + ("" if c == 1 else "s"), transform=tr,
                    ha="center", va="bottom", fontsize=9.5, color="#191919", fontweight="bold")
        ax.set_title(f"{ds}  ({len(y_te):,} test rows)", loc="left", fontsize=11, fontweight="bold")
        ticks = inv(np.linspace(0, fwd(right), 6)[1:])
        ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([float(f"{t:.2g}") for t in ticks]))
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:g}"))
        ax.grid(True, color="#d9d9d9", lw=0.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ax in axes.flat[len(names):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("P(Y > y)")
    h, lab = axes.flat[0].get_legend_handles_labels()
    k = lab.index("test rows") + 1
    fig.legend(h[:k], lab[:k], loc="upper left", bbox_to_anchor=(0.005, 0.918), ncol=k, frameon=False, fontsize=11,
               handlelength=3)
    fig.legend(h[k:], lab[k:], loc="upper left", bbox_to_anchor=(0.005, 0.893), ncol=4, frameon=False, fontsize=11,
               handlelength=2.5)
    fig.suptitle(f"Tail track, {'upper half' if start else 'whole distribution'}: test targets (black) against one "
                 "sample per test row from the predicted distribution", x=0.01, ha="left", fontsize=14,
                 fontweight="bold")
    fig.text(0.01, 0.955, "If the model is marginally calibrated, its curve lies on the black curve. Right of it: too "
             "much predicted tail mass; left of it: too little.\nShaded bands and arrows: tail regions of the test "
             f"rows, with the number of test rows in each. {axis_note}Draw 0, {tcfg.CONTEXT_SIZE} training rows.",
             fontsize=10.5, color="#666666", va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    path = out / "figures" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["sample", "plot"])
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--dataset_index", type=int)
    p.add_argument("--models", nargs="+", default=list(COLORS))
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    if a.mode == "sample":
        sample(tcfg.DATASETS[a.dataset_index], a.models, a.output_dir, a.seed)
    else:
        # 1/3 compacts the far tail, though less than a log axis would
        print(plot(a.output_dir, 1 / 3, 0.5, "marginal_ecdf.png", "x axis: (y − median)^(1/3). "))
        print(plot(a.output_dir, 1.0, 0.0, "marginal_ecdf_linear.png", "x axis: linear. "))
