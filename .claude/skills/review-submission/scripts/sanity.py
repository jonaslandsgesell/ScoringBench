"""Sanity checks for a submitted results parquet.

usage: python -I sanity.py <output_univariate dir> <model>
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

d, model = sys.argv[1], sys.argv[2]
t = pd.read_parquet(os.path.join(d, f"{model}.parquet"))
others = {os.path.basename(f)[:-8]: pd.read_parquet(f)
          for f in glob.glob(os.path.join(d, "*.parquet")) if os.path.basename(f)[:-8] != model}
print(f"{model}: {t.shape[0]} rows, {t.dataset.nunique()} datasets; {len(others)} other models")
print("model column:", t.model.unique().tolist())

# schema
cols = set(t.columns)
for m, o in others.items():
    diff = set(o.columns) ^ cols
    if diff - {"error", "error_type"}:
        print("SCHEMA DIFF vs", m, sorted(diff))

# coverage
all_ds = set().union(*(set(o.dataset) for o in others.values()))
print("folds per dataset:", t.groupby("dataset").fold.nunique().value_counts().to_dict())
print("datasets missing:", sorted(all_ds - set(t.dataset)), " extra:", sorted(set(t.dataset) - all_ds))

# NaN / inf
num = t.select_dtypes("number")
nan = num.isna().sum()
print("NaN per column:", nan[nan > 0].to_dict())
print("inf count:", int(np.isinf(num).sum().sum()))
newest = max(others, key=lambda m: os.path.getmtime(os.path.join(d, f"{m}.parquet")))
for m in dict.fromkeys([newest] + list(others)[:0]):
    x = t.merge(others[m], on=["dataset", "fold"], suffixes=("", "_r"))
    if "cde_loss" in x and "cde_loss_r" in x:
        print(f"vs {m}: discrete_y agree {(x.discrete_y == x.discrete_y_r).mean():.3f}, "
              f"density-NaN pattern agree {(x.cde_loss.isna() == x.cde_loss_r.isna()).mean():.3f}")

# identities
print("crps == crts_alpha_2.0:", np.allclose(t.crps, t["crts_alpha_2.0"]),
      " crps == energy_score_beta_1.0:", np.allclose(t.crps, t["energy_score_beta_1.0"]))

# MAE (median) vs RMSE (mean)
v = t[t.mae > t.rmse * 1.0001].assign(ratio=lambda z: z.mae / z.rmse)
print(f"\nfolds with mae > rmse (median/mean disagree): {len(v)}")
if len(v):
    print(v.sort_values("ratio", ascending=False)[["dataset", "fold", "mae", "rmse", "crps", "ratio"]]
          .round(4).to_string(index=False))
print("coverage means:", {k: round(t[f"coverage_{k}"].mean(), 3) for k in [20, 40, 60, 80, 90, 95]})

# plausibility vs field
keep = ["dataset", "fold", "model", "crps", "rmse", "mae", "interval_score_90"]
a = pd.concat([o[keep] for o in others.values()] + [t[keep]])
g = a.groupby(["dataset", "model"]).mean(numeric_only=True).reset_index()
for met in ["crps", "rmse", "mae", "interval_score_90"]:
    p = g.pivot(index="dataset", columns="model", values=met)
    rk = p.rank(axis=1)[model]
    rest = p.drop(columns=model)
    to_best = p[model] / rest.min(axis=1)
    to_med = p[model] / rest.median(axis=1)
    print(f"\n{met}: rank median {rk.median():.1f} mean {rk.mean():.1f} of {p.shape[1]}; "
          f"#best {int((rk == 1).sum())}; ratio to median model q05/q50/q95 "
          f"{np.nanquantile(to_med, [.05, .5, .95]).round(3)}")
    print("  >5% better than best other model:", to_best[to_best < 0.95].round(3).to_dict())
    print("  worst vs best:", to_best.sort_values(ascending=False).head(5).round(2).to_dict())
p = g.pivot(index="dataset", columns="model", values="crps")
h2h = {m: round(float((p[model] < p[m]).mean()), 2) for m in p.columns if m != model}
print("\ncrps head-to-head win fraction (top 10 opponents by win frac ascending):",
      dict(sorted(h2h.items(), key=lambda kv: kv[1])[:10]))
