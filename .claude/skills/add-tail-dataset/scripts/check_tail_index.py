"""Does a regression target have a heavy upper tail at the levels the tail track tests?

The track thresholds at q0.99 of the training targets, so the check looks at the top 1% of the whole target:
- xi4: the generalized Pickands estimator (Pickands 1975; Segers 2005) with ratio 4 at level s = 0.01, i.e.
  log[(Q(1-s/16) - Q(1-s/4)) / (Q(1-s/4) - Q(1-s))] / log 4. Valid for every sign of xi.
- moment: the Dekkers, Einmahl & de Haan (1989) estimator on the top 1%. Valid for every sign of xi.
Both get a 90% bootstrap interval. HEAVY needs both lower bounds above 0: two estimators that disagree
(a mixture of clusters, as in sgemm) fail. Ties widen the intervals but do not bias them.

    python .claude/skills/add-tail-dataset/scripts/check_tail_index.py --dataset_index 0 1 2
    python .claude/skills/add-tail-dataset/scripts/check_tail_index.py --openml_id 42571
    python .claude/skills/add-tail-dataset/scripts/check_tail_index.py --parquet data/x.parquet --target_col target
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

S = 0.01            # the track's right threshold is q0.99
R = 4               # Pickands ratio; r = 4 has 3-4x lower variance than r = 2 at the same deepest level
MIN_DEEPEST = 30    # rows beyond Q(1 - s/16) needed for xi4, as the N(1 - p) >= 30 rule of the real-data tail benchmark
B = 500             # bootstrap draws


def upper(xdesc: np.ndarray, n: int, p: float) -> float:
    """Empirical (1 - p)-quantile of a sample of size n, from its values sorted in decreasing order."""
    return xdesc[max(int(np.ceil(n * p)), 1) - 1]


def xi4(xdesc: np.ndarray, n: int) -> float:
    q0, q1, q2 = (upper(xdesc, n, S / R ** j) for j in range(3))
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.log((q2 - q1) / (q1 - q0)) / np.log(R))


def moment(xdesc: np.ndarray, k: int) -> float:
    if xdesc[k] <= 0:
        return float("nan")
    lg = np.log(xdesc[:k]) - np.log(xdesc[k])
    m1, m2 = lg.mean(), (lg ** 2).mean()
    return float(m1 + 1 - 0.5 / (1 - m1 ** 2 / m2)) if m2 > 0 else float("nan")


def check(name: str, y: np.ndarray, rng: np.random.Generator) -> dict:
    y = y[np.isfinite(y)]
    n = len(y)
    row = {"dataset": name, "rows": n, "share_zero": round(float(np.mean(y == 0)), 3)}
    if n * S / R ** 2 < MIN_DEEPEST:
        return row | {"verdict": f"TOO FEW ROWS (need {int(MIN_DEEPEST * R ** 2 / S)})"}
    xd = -np.sort(-y)
    k = int(n * S)
    row["distinct_top1%"] = len(np.unique(xd[:k]))
    # Bootstrap: only the top M order statistics matter, so resample how often each of them is drawn.
    M = min(n - 1, 2 * k + 500)
    counts = rng.multinomial(n, np.r_[np.full(M, 1 / n), 1 - M / n], size=B)[:, :M]
    boot = np.array([(xi4(xb, n), moment(xb, k)) for xb in (np.repeat(xd[:M], c) for c in counts)])
    for j, (label, est) in enumerate((("xi4", xi4(xd, n)), ("moment", moment(xd, k)))):
        lo, hi = np.nanquantile(boot[:, j], [0.05, 0.95])
        row[label] = f"{est:+.2f} [{lo:+.2f}, {hi:+.2f}]"
        row[f"{label}_lo"] = lo
    heavy = row["xi4_lo"] > 0 and row["moment_lo"] > 0
    return row | {"verdict": "HEAVY" if heavy else "NOT HEAVY"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset_index", type=int, nargs="*", help="entries of tail/config.py DATASETS")
    p.add_argument("--openml_id", type=int, nargs="*")
    p.add_argument("--parquet")
    p.add_argument("--target_col", default="target")
    a = p.parse_args()
    rng = np.random.default_rng(0)
    rows = []
    if a.dataset_index is not None:
        from scoringbench.univariate.tail import config as tcfg
        from scoringbench.univariate.tail.runner import load_tail_dataset
        for i in a.dataset_index or range(len(tcfg.DATASETS)):
            ds = tcfg.DATASETS[i]
            if ds.get("source") == "parquet":   # the target column is enough here
                y = pd.read_parquet(ds["path"], columns=[ds["target_col"]])[ds["target_col"]]
            else:
                y = load_tail_dataset(ds)[1]
            rows.append(check(f"[{i}] {ds['name']}", y.to_numpy(dtype=float), rng))
    for oid in a.openml_id or []:
        from scoringbench.univariate.datasets import load_dataset
        rows.append(check(f"openml {oid}", load_dataset({"id": oid})[1].to_numpy(dtype=float), rng))
    if a.parquet:
        y = pd.read_parquet(a.parquet, columns=[a.target_col])[a.target_col]
        rows.append(check(a.parquet, y.to_numpy(dtype=float), rng))
    df = pd.DataFrame(rows).drop(columns=["xi4_lo", "moment_lo"], errors="ignore")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
