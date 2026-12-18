"""Pooled tail calibration report (Allen, Koh, Segers & Ziegel 2025); the per-draw errors are ranked by autorank.

For each model, dataset and threshold u, pooled over the draws:

* occurrence ratio = (test rows above u) / (sum over test rows of the predicted 1 - F(u)).
  1 is calibrated; above 1 the model predicts too few exceedances; inf means it puts no mass above u.
* severity: the Kolmogorov-Smirnov distance of the excess PITs (F(y) - F(u)) / (1 - F(u)) of the rows
  above u from the uniform law. 0 is calibrated.

    python -m scoringbench.univariate.tail.calibration --output_dir output/output_tail_univariate_d1_n1000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

THRESHOLDS = ("q99", "max", "cond")


def calibration_table(output_dir: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(Path(output_dir, "raw").glob("*/*.parquet")):
        d = pd.read_parquet(f)
        if "tail_calibration" not in d:
            continue
        cal = [json.loads(s) for s in d["tail_calibration"].dropna()]
        for t in THRESHOLDS:
            n_exc = sum(c[t]["n_exc"] for c in cal)
            expected = sum(c[t]["expected"] for c in cal)
            pit = np.concatenate([np.asarray(c[t]["pit"], dtype=float) for c in cal])
            ks = stats.kstest(pit, "uniform") if len(pit) else None
            rows.append({"model": f.parent.name, "dataset": f.stem, "threshold": t, "draws": len(cal),
                         "n_exc": n_exc, "expected": expected,
                         "occurrence_ratio": n_exc / expected if expected > 0 else np.inf,
                         "pit_ks": ks.statistic if ks else np.nan, "pit_ks_p": ks.pvalue if ks else np.nan})
    return pd.DataFrame(rows)


def plot(table: pd.DataFrame, path: Path) -> None:
    models = (table[table.threshold == "q99"].groupby("model").pit_ks.median().sort_values().index.tolist())
    y = {m: i for i, m in enumerate(models)}
    fig, axes = plt.subplots(2, len(THRESHOLDS), figsize=(15, 7.5), sharey=True)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.83, bottom=0.08, hspace=0.38, wspace=0.08)
    cap = 2 ** 5
    for j, t in enumerate(THRESHOLDS):
        sub = table[table.threshold == t]
        for row, (col, xlabel) in enumerate((("occurrence_ratio", "occurrence ratio (log scale; 1 = calibrated)"),
                                             ("pit_ks", "excess-PIT KS distance (0 = calibrated)"))):
            ax = axes[row, j]
            for m in models:
                v = sub[sub.model == m][col].to_numpy(dtype=float)
                if col == "occurrence_ratio":
                    inf = ~np.isfinite(v)
                    v = np.clip(np.where(inf, cap, v), 1 / cap, cap)
                    ax.scatter(v, np.full(len(v), y[m]), s=28, zorder=3,
                               facecolors=np.where(inf, "white", "#9a9a9a").tolist(), edgecolors="#555555", lw=0.8)
                    if len(v):
                        ax.scatter([np.median(v)], [y[m]], marker="|", s=260, color="#1a1a1a", zorder=4, lw=2)
                else:
                    v = v[np.isfinite(v)]
                    ax.scatter(v, np.full(len(v), y[m]), s=28, color="#9a9a9a", edgecolors="#555555", lw=0.8, zorder=3)
                    if len(v):
                        ax.scatter([np.median(v)], [y[m]], marker="|", s=260, color="#1a1a1a", zorder=4, lw=2)
            if col == "occurrence_ratio":
                ax.set_xscale("log", base=2)
                ax.set_xlim(1 / cap / 1.4, cap * 1.4)
                ax.axvline(1, color="#1a1a1a", lw=1, ls=":")
            else:
                ax.set_xlim(-0.02, 1.0)
                ax.axvline(0, color="#1a1a1a", lw=1, ls=":")
            ax.set_title(f"u = {dict(q99='q0.99(y_train)', max='max(y_train)', cond='u(x), 5% exceedance')[t]}",
                         loc="left", fontsize=10.5, fontweight="bold")
            ax.set_xlabel(xlabel, fontsize=9)
            ax.grid(axis="x", color="#e6e6e6", lw=0.8)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_yticks(range(len(models)), models, fontsize=9.5)
    fig.text(0.13, 0.965, "Tail calibration per model: one dot per dataset (pooled over draws), bar = median",
             fontsize=14, fontweight="bold")
    fig.text(0.13, 0.895, "Top: observed / predicted exceedances of u; above 1 = too few predicted. Open circle at "
             f"the right edge: no predicted mass above u. Ratios beyond 1/{cap} or {cap} are drawn at the edge.\n"
             "Bottom: distance of the excess PITs above u from uniform. A diagnostic (Allen et al. 2025), not a ranking.",
             fontsize=9.5, color="#555555")
    fig.savefig(path, dpi=160, facecolor="white")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output_dir", required=True)
    out = Path(parser.parse_args().output_dir)
    table = calibration_table(out)
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(fig_dir / "tail_calibration.csv", index=False)
    plot(table, fig_dir / "tail_calibration.png")
    print(table.groupby(["threshold", "model"])[["occurrence_ratio", "pit_ks"]].median().round(3).to_string())
    print(f"\nWrote {fig_dir / 'tail_calibration.csv'} and {fig_dir / 'tail_calibration.png'}")


if __name__ == "__main__":
    main()
