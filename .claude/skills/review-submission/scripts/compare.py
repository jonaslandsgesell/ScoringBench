"""Compare reproduced raw per-fold scores with a submitted (reported) parquet.

usage: python -I compare.py <submitted model parquet> <repro raw dir> [--tol 0.01] [--all]

For every dataset it prints a table: metric | rerun | reported | % error (of the fold means) |
max per-fold % error | status, then a summary across datasets. By default the table lists the
key metrics plus any metric that misses the tolerance; --all lists every compared metric.

Graded ("core") = every float score except timings, pit_ks_pvalue, coverages (graded as an
absolute difference instead) and the informational density/shape columns (shown, not graded).
"headline" = crps, rmse, mae, interval_score_90: tail-weighted scores (crts_alpha_1.01, wcrps_*)
are much more sensitive to hardware-level noise, so the summary shows both.
Exit code 1 if any core metric misses the tolerance on any fold.
"""
import argparse
import glob
import os

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("submitted")
ap.add_argument("raw_dir")
ap.add_argument("--tol", type=float, default=0.01)
ap.add_argument("--all", action="store_true", help="list every compared metric")
a = ap.parse_args()

sub = pd.read_parquet(a.submitted)
EXCLUDE = {"fold", "fit_time", "predict_time", "train_time", "pit_ks_pvalue"}
INFO = {"pit_ks_stat", "cde_loss", "dpd_beta_0.01", "dpd_beta_0.2", "dpd_beta_0.5", "dpd_beta_1.0",
        "pseudospherical_alpha_1.5", "pseudospherical_alpha_2.0", "pseudospherical_alpha_3.0",
        "sharpness", "dispersion"}
HEADLINE = ["crps", "rmse", "mae", "interval_score_90"]
KEY = HEADLINE + ["r2", "coverage_90", "crts_alpha_1.01", "wcrps_left", "wcrps_right",
                  "energy_score_beta_0.5", "cde_loss"]


def is_cov(c):
    return c.startswith("coverage_")


files = sorted(glob.glob(os.path.join(a.raw_dir, "*.parquet")))
if not files:
    raise SystemExit(f"no parquets in {a.raw_dir}")

ok, summary = True, []
for f in files:
    r = pd.read_parquet(f).set_index("fold")
    ds = r.dataset.iloc[0]
    s = sub[sub.dataset == ds].set_index("fold")
    if set(r.index) != set(s.index):
        print(f"\n## {ds}: fold mismatch rerun {sorted(r.index)} vs reported {sorted(s.index)}")
        ok = False
        summary.append((ds, float("nan"), float("nan"), "-", "FAIL"))
        continue
    s = s.loc[r.index]
    num = [c for c in r.columns if c in s.columns and r[c].dtype.kind == "f" and c not in EXCLUDE]

    rows = []
    for c in num:
        if r[c].isna().all() and s[c].isna().all():
            continue
        if is_cov(c):  # absolute difference, in percentage points
            err_mean = abs(r[c].mean() - s[c].mean())
            err_fold = (r[c] - s[c]).abs().max()
        else:
            err_mean = abs(r[c].mean() - s[c].mean()) / max(abs(s[c].mean()), 1e-12)
            err_fold = ((r[c] - s[c]).abs() / s[c].abs().clip(lower=1e-12)).max()
        graded = c not in INFO
        status = ("PASS" if err_fold < a.tol else "FAIL") if graded else "info"
        rows.append(dict(metric=c, rerun=r[c].mean(), reported=s[c].mean(),
                         err_mean=err_mean, err_fold=err_fold, status=status, is_cov=is_cov(c)))
    t = pd.DataFrame(rows).set_index("metric")
    graded_t = t[t.status != "info"]
    passed = bool((graded_t.status == "PASS").all())
    ok &= passed
    core = graded_t[~graded_t.is_cov]
    head = float(t.loc[[m for m in HEADLINE if m in t.index], "err_fold"].max())
    worst = core.err_fold.idxmax() if len(core) else "-"
    summary.append((ds, head, float(core.err_fold.max()) if len(core) else 0.0, worst,
                    "PASS" if passed else "FAIL"))

    show = t if a.all else t[t.index.isin(KEY) | (t.status == "FAIL")]
    order = [m for m in KEY if m in show.index] + [m for m in show.index if m not in KEY]
    show = show.loc[order]
    print(f"\n## {ds}  ({len(r)} folds; values are fold means)  -> {'PASS' if passed else 'FAIL'}")
    print(f"| {'metric':26s} | {'rerun':>12s} | {'reported':>12s} | {'% error':>9s} | {'max fold % err':>14s} | status |")
    print(f"|{'-' * 28}|{'-' * 14}|{'-' * 14}|{'-' * 11}|{'-' * 16}|--------|")
    for m, x in show.iterrows():
        unit = " pp" if x.is_cov else "%"
        k = 100.0
        print(f"| {m:26s} | {x.rerun:12.6g} | {x.reported:12.6g} | {x.err_mean * k:7.3f}{unit:2s}"
              f" | {x.err_fold * k:12.3f}{unit:2s} | {x.status:6s} |")

print(f"\n## Summary (tolerance {a.tol:.0%} per fold; coverages as absolute difference)")
print(f"| {'dataset':28s} | {'headline max %':>14s} | {'all scores max %':>16s} | {'worst metric':22s} | status |")
print(f"|{'-' * 30}|{'-' * 16}|{'-' * 18}|{'-' * 24}|--------|")
for ds, head, allmax, worst, st in summary:
    print(f"| {ds:28s} | {head * 100:13.3f}% | {allmax * 100:15.3f}% | {worst:22s} | {st:6s} |")
print("\nOVERALL:", "PASS" if ok else "FAIL")
raise SystemExit(0 if ok else 1)
