"""End-to-end check of the tail track against simulated data with a known conditional law.

Oracle forecasters (TRUE and deliberately wrong tails) go through the real pipeline
(``run_tail_benchmark`` -> ``run_fold`` -> ``_evaluator`` -> ``tail_scores``), each in two
representations: a dense quantile head (``from_multi_quantile``) and a grid-native histogram
(``from_histogram(is_grid_native=True)``). Then it measures row-level power, the sparse
exceedance rule, and non-finite values.

    PYTHONPATH=. python scripts/validate_tail_track.py --out <dir> [--n_resamples 5] [--stages all]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit, logit

from scoringbench.univariate.tail import config as tcfg
from scoringbench.univariate.tail import runner
from scoringbench.univariate.tail.metrics import fz0_shift, tail_scores
from scoringbench.univariate.wrappers import DistributionPrediction, ProbabilisticWrapper

ALPHA_TAIL = 0.9    # LIGHT / HEAVY / SCALE change the law above this level only
ALPHA_BODY = 0.8    # BODY changes the law below this level only
BODY_SHIFT = 1.0    # BODY moves the quantile at level 0 down by this many scale units
SCALE_FACTOR = 1.2  # SCALE stretches the excess above the 0.9 quantile by 20%
LEVELS_Q = np.linspace(0.001, 0.999, 999)   # TabICL's quantile grid
_extra = 1.0 - np.logspace(np.log10(5e-4), -7, 40)
LEVELS_QFINE = np.unique(np.concatenate([1.0 - _extra[::-1], LEVELS_Q, _extra]))
AF = expit(np.linspace(logit(1e-10), logit(1 - 1e-10), 6000))   # levels used to invert Q into F
N_HIST_EDGES = 800
CHUNK = 2_000       # test rows scored at once

TAIL_COLS = ["twcrps_right_q99", "twcrps_right_q99_smooth", "twcrps_right_cond", "fz0_right"]
BULK_COLS = ["crps"]
COLS = TAIL_COLS + BULK_COLS
VARIANTS = ["TRUE", "LIGHT", "HEAVY", "BODY", "SCALE", "GAUSS"]


# ---------------------------------------------------------------------------
# Simulated laws: y = loc(x) + scale(x) * Z, Z with a tail parameter theta(x) from a finite set
# ---------------------------------------------------------------------------

class Setting:
    name: str
    thetas: np.ndarray

    def base_ppf(self, a: np.ndarray, theta: float) -> np.ndarray:
        raise NotImplementedError

    def theta_wrong(self, theta: float, variant: str) -> float:
        raise NotImplementedError

    def group(self, X: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    def loc(self, X: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    def scale(self, X: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    def std_ppf(self, variant: str, g: int, a: np.ndarray) -> np.ndarray:
        """Standardized quantile function of a forecaster variant for tail group g."""
        th = self.thetas[g]
        z = self.base_ppf(a, th)
        zt = self.base_ppf(np.array([ALPHA_TAIL]), th)[0]
        if variant in ("LIGHT", "HEAVY"):
            th2 = self.theta_wrong(th, variant)
            z2 = self.base_ppf(a, th2) * zt / self.base_ppf(np.array([ALPHA_TAIL]), th2)[0]
            return np.where(a > ALPHA_TAIL, z2, z)
        if variant == "SCALE":
            return np.where(a > ALPHA_TAIL, zt + SCALE_FACTOR * (z - zt), z)
        if variant == "BODY":
            return np.where(a < ALPHA_BODY, z - BODY_SHIFT * (ALPHA_BODY - a) / ALPHA_BODY, z)
        return z

    def sample(self, n: int, rng: np.random.Generator) -> tuple[pd.DataFrame, np.ndarray]:
        X = pd.DataFrame({"x1": rng.uniform(size=n), "x2": rng.uniform(size=n), "x3": rng.normal(size=n)})
        g = self.group(X)
        u = rng.uniform(size=n)
        z = np.empty(n)
        for k in np.unique(g):
            m = g == k
            z[m] = self.base_ppf(u[m], self.thetas[k])
        return X, self.loc(X) + self.scale(X) * z


class StudentT(Setting):
    """y = 2 x1 + (0.5 + x2) T_3: signed, the tail scale depends on x."""
    name = "synth_t3_scale"
    thetas = np.array([3.0])

    def base_ppf(self, a, theta):
        return stats.t.ppf(a, theta)

    def theta_wrong(self, theta, variant):
        return {"LIGHT": 10.0, "HEAVY": 1.5}[variant]

    def group(self, X):
        return np.zeros(len(X), dtype=int)

    def loc(self, X):
        return 2.0 * X["x1"].to_numpy()

    def scale(self, X):
        return 0.5 + X["x2"].to_numpy()


class GPD(Setting):
    """y = (1 + x2) GPD(xi(x)), xi = 0.05 + 0.45 round(49 x1) / 49: the tail index depends on x."""
    name = "synth_gpd_xi"
    thetas = 0.05 + 0.45 * np.arange(50) / 49

    def base_ppf(self, a, theta):
        if abs(theta) < 1e-9:
            return -np.log1p(-a)
        return ((1.0 - a) ** (-theta) - 1.0) / theta

    def theta_wrong(self, theta, variant):
        return theta + {"LIGHT": -0.3, "HEAVY": 0.3}[variant]

    def group(self, X):
        return np.rint(49 * X["x1"].to_numpy()).astype(int)

    def loc(self, X):
        return np.zeros(len(X))

    def scale(self, X):
        return 1.0 + X["x2"].to_numpy()


SETTINGS = {s.name: s for s in (StudentT(), GPD())}


# ---------------------------------------------------------------------------
# Oracle forecasters
# ---------------------------------------------------------------------------

class Oracle(ProbabilisticWrapper):
    """A known law; ``fit`` only records the training range (GAUSS fits a linear-Gaussian model)."""

    _cache: dict = {}

    def __init__(self, setting: Setting, variant: str, rep: str, edges: np.ndarray | None = None):
        self.s, self.variant, self.rep, self.edges = setting, variant, rep, edges

    def fit(self, X, y):
        self._set_train_range(y)
        if self.variant == "GAUSS":
            A = np.column_stack([np.ones(len(X)), X.to_numpy(dtype=float)])
            self._beta, *_ = np.linalg.lstsq(A, np.asarray(y, float), rcond=None)
            self._sigma = float(np.std(np.asarray(y, float) - A @ self._beta, ddof=A.shape[1]))
        return self

    def _table(self, levels: np.ndarray, key: str) -> np.ndarray:
        k = (self.s.name, self.variant, key)
        if k not in Oracle._cache:
            Oracle._cache[k] = np.stack([self.s.std_ppf(self.variant, g, levels)
                                         for g in range(len(self.s.thetas))])
        return Oracle._cache[k]

    def predict_distribution(self, X):
        if self.variant == "GAUSS":
            mu = np.column_stack([np.ones(len(X)), X.to_numpy(dtype=float)]) @ self._beta
            if self.rep == "h":
                F = stats.norm.cdf((self.edges[None, :] - mu[:, None]) / self._sigma)
                return self._hist(F)
            levels = LEVELS_Q
            q = mu[:, None] + self._sigma * stats.norm.ppf(levels)[None, :]
            return DistributionPrediction.from_multi_quantile(q, levels, train_range=self._y_train_range)
        g, loc, sc = self.s.group(X), self.s.loc(X), self.s.scale(X)
        if self.rep == "h":
            ZF = self._table(AF, "AF")
            F = np.empty((len(X), len(self.edges)))
            for k in np.unique(g):
                m = g == k
                F[m] = np.interp((self.edges[None, :] - loc[m, None]) / sc[m, None], ZF[k], AF)
            return self._hist(F)
        levels = LEVELS_QFINE if self.rep == "qfine" else LEVELS_Q
        Z = self._table(levels, self.rep)
        q = loc[:, None] + sc[:, None] * Z[g]
        return DistributionPrediction.from_multi_quantile(q, levels, train_range=self._y_train_range)

    def _hist(self, F: np.ndarray) -> DistributionPrediction:
        """Shared borders; mass outside the outer borders is lumped into the outer bins."""
        p = np.diff(F, axis=1)
        p[:, 0] += F[:, 0]
        p[:, -1] += 1.0 - F[:, -1]
        return DistributionPrediction.from_histogram(self.edges, np.maximum(p, 0.0),
                                                     train_range=self._y_train_range, is_grid_native=True)


def hist_edges(s: Setting, seed: int) -> np.ndarray:
    """Shared borders at quantiles 1e-6 .. 1 - 1e-6 of the true marginal law (TabPFN-like bar grid)."""
    _, y = s.sample(2_000_000, np.random.default_rng([seed, 99]))
    lv = expit(np.linspace(logit(1e-6), logit(1 - 1e-6), N_HIST_EDGES))
    return np.unique(np.quantile(y, lv))


def factories(s: Setting, edges: np.ndarray) -> dict:
    out = {}
    for v in VARIANTS:
        out[f"{v}_q"] = (lambda v=v: Oracle(s, v, "q"))
        out[f"{v}_h"] = (lambda v=v: Oracle(s, v, "h", edges))
    out["TRUE_qfine"] = lambda: Oracle(s, "TRUE", "qfine")
    return out


# ---------------------------------------------------------------------------
# Stage 1: the real pipeline
# ---------------------------------------------------------------------------

def stage_pipeline(out: Path, n_test: int, n_resamples: int, context: int, seed: int,
                   settings: list[str], n_pool: int = 60_000) -> pd.DataFrame:
    data = {}
    for name in settings:
        X, y = SETTINGS[name].sample(n_test + n_pool, np.random.default_rng([seed, 1, len(name)]))
        data[name] = (X, pd.Series(y))
    runner.load_tail_dataset = lambda ds: data[ds["name"]]   # target_discreteness is left as is
    for name in settings:
        s = SETTINGS[name]
        runner.run_tail_benchmark([{"name": name}], factories(s, hist_edges(s, seed)), out,
                                  context_size=context, n_resamples=n_resamples, n_test=n_test, seed=seed)
    frames = [pd.read_parquet(f) for f in (out / "raw").glob("*/*.parquet")]
    return pd.concat(frames, ignore_index=True)


def summarize(df: pd.DataFrame, log) -> None:
    for ds, d in df.groupby("dataset"):
        log(f"\n=== {ds}: mean over resamples (SE over resamples), n_resamples = {d['fold'].nunique()} ===")
        if "discrete_y" in d:
            log(f"discrete_y flagged: {bool(d['discrete_y'].any())}")
        cols = [c for c in COLS if c in d]
        mean = d.groupby("model")[cols].mean()
        se = d.groupby("model")[cols].sem()
        tab = mean.map(lambda v: f"{v:.5g}") + " (" + se.map(lambda v: f"{v:.2g}") + ")"
        log(tab.to_string())
        log("\nBest model per column (all reps / quantile head / histogram):")
        for c in cols:
            m = mean[c].dropna()
            if m.empty:
                log(f"  {c:14s} all NaN")
                continue
            parts = []
            for suf in ("", "_q", "_h"):
                mm = m[[i for i in m.index if suf == "" or i.endswith(suf)]]
                o = mm.sort_values()
                parts.append(f"{o.index[0]} (next {o.index[1]}, gap {o.iloc[1] - o.iloc[0]:.3g})")
            log(f"  {c:14s} " + " | ".join(parts))
        log("\nPaired difference wrong - TRUE (same representation), mean over resamples, t-stat, p (paired t):")
        rows = []
        for rep in ("q", "h"):
            base = d[d["model"] == f"TRUE_{rep}"].set_index("fold")
            for v in VARIANTS[1:]:
                w = d[d["model"] == f"{v}_{rep}"].set_index("fold")
                r = {"model": f"{v}_{rep}"}
                for c in cols:
                    diff = (w[c] - base[c]).dropna()
                    if len(diff) < 2:
                        r[c] = "nan"
                        continue
                    if not diff.std() > 0:
                        r[c] = f"{diff.mean():+.3g} (constant)"
                        continue
                    t = diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff)))
                    p = stats.ttest_rel(w[c].loc[diff.index], base[c].loc[diff.index]).pvalue
                    r[c] = f"{diff.mean():+.3g} t={t:.1f} p={p:.2g}"
                rows.append(r)
            fine = d[d["model"] == "TRUE_qfine"].set_index("fold")
            if rep == "q" and len(fine):
                r = {"model": "TRUE_qfine"}
                for c in cols:
                    diff = (fine[c] - base[c]).dropna()
                    r[c] = f"{diff.mean():+.3g} sd={diff.std(ddof=1):.2g}" if len(diff) > 1 else "nan"
                rows.append(r)
        log(pd.DataFrame(rows).set_index("model").to_string())
        nonfin = {c: int((~np.isfinite(d[c].astype(float))).sum()) for c in cols}
        log(f"\nNon-finite resample values per column: {nonfin}")


# ---------------------------------------------------------------------------
# Stage 2: row-level scores, representation limit, power
# ---------------------------------------------------------------------------

def row_scores(model, X: pd.DataFrame, y: np.ndarray, thr: dict, c: float, sigma: float) -> dict:
    parts = []
    for s in range(0, len(y), CHUNK):
        sl = slice(s, s + CHUNK)
        parts.append(tail_scores(model.predict_distribution(X.iloc[sl]), y[sl],
                                 {k: thr[k][sl] for k in ("right_q99", "right_cond")}, {"right": c},
                                 {"right_q99": sigma}, []))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def stage_rows(name: str, n_rows: int, context: int, seed: int, log, n_boot: int = 300) -> None:
    s = SETTINGS[name]
    rng = np.random.default_rng([seed, 7, len(name)])
    X_ctx, y_ctx = s.sample(context, rng)
    X, y = s.sample(n_rows, rng)
    thr = {"right_q99": np.full(n_rows, np.quantile(y_ctx, 0.99)), "right_max": np.full(n_rows, y_ctx.max()),
           "right_cond": runner.reference_u(X_ctx, y_ctx, X, 0.95)}
    c = fz0_shift(y_ctx)
    log(f"\n=== Row level, {name}: one context of {context}, {n_rows} fresh test rows ===")
    log(f"test rows above u: { {k: int((y > u).sum()) for k, u in thr.items()} }")
    log(f"FZ0 shift c = {c:.4g}; test rows with y + c < 0: {int((y + c < 0).sum())}")
    # BODY must match TRUE above u: rows where u lies below the true 0.8 quantile break that.
    q80 = s.loc(X) + s.scale(X) * np.array([s.std_ppf("TRUE", g, np.array([ALPHA_BODY]))[0]
                                             for g in range(len(s.thetas))])[s.group(X)]
    log("fraction of rows with u < true q0.8 (BODY differs from TRUE above u there): "
        + str({k: round(float((u < q80).mean()), 5) for k, u in thr.items()}))
    edges = hist_edges(s, seed)
    models = {"TRUE_q": Oracle(s, "TRUE", "q"), "TRUE_qfine": Oracle(s, "TRUE", "qfine"),
              "TRUE_h": Oracle(s, "TRUE", "h", edges)}
    for v in ("LIGHT", "HEAVY", "BODY", "SCALE"):
        models[f"{v}_q"] = Oracle(s, v, "q")
        models[f"{v}_h"] = Oracle(s, v, "h", edges)
    sc = {}
    for k, m in models.items():
        t0 = time.perf_counter()
        sc[k] = row_scores(m.fit(X_ctx, y_ctx), X, y, thr, c, runner.smooth_sigmas(y_ctx)["right_q99"])
        log(f"  scored {k} in {time.perf_counter() - t0:.1f}s")
    log("\nNon-finite row values per model/column:")
    for k, d in sc.items():
        bad = {c_: int((~np.isfinite(v)).sum()) for c_, v in d.items() if (~np.isfinite(v)).any()}
        log(f"  {k}: {bad if bad else 'none'}")

    # Representation limit of the quantile head: no mass beyond max(train_hi, q_0.999).
    tq = Oracle(s, "TRUE", "q").fit(X_ctx, y_ctx)
    hi = []
    for st in range(0, n_rows, CHUNK):
        e = np.atleast_2d(tq.predict_distribution(X.iloc[st:st + CHUNK]).native.bin_edges)
        hi.append(np.broadcast_to(e[:, -1], (min(CHUNK, n_rows - st),)))
    hi = np.concatenate(hi)
    log(f"\nQuantile head TRUE_q: test rows above its support top max(train_hi, q0.999): "
        f"{int((y > hi).sum())} of {n_rows} ({(y > hi).mean():.2e}); rows with q0.999 > train max: "
        f"{(hi > y_ctx.max()).mean():.3f}")
    log("Row-level mean (SE) of TRUE_qfine - TRUE_q and TRUE_h - TRUE_q (negative = the fuller tail scores better):")
    for other in ("TRUE_qfine", "TRUE_h"):
        log(f"  {other}: " + ", ".join(
            f"{c_} {np.mean(sc[other][c_] - sc['TRUE_q'][c_]):+.3g} ({np.std(sc[other][c_] - sc['TRUE_q'][c_]) / np.sqrt(n_rows):.2g})"
            for c_ in COLS))

    log("\nRow-level paired z = mean(wrong - TRUE) / SE, all rows (positive = TRUE better):")
    zt = {}
    for rep in ("q", "h"):
        for v in ("LIGHT", "HEAVY", "BODY", "SCALE"):
            k = f"{v}_{rep}"
            zt[k] = {c_: (lambda d_: f"{d_.mean():+.3g} z={d_.mean() / (d_.std() / np.sqrt(len(d_))) if d_.std() > 0 else 0:.1f}")(
                sc[k][c_] - sc[f"TRUE_{rep}"][c_]) for c_ in COLS}
    log(pd.DataFrame(zt).T.to_string())

    log(f"\nPower: subsamples of n test rows (without replacement, {n_boot} reps). "
        "win = mean(wrong) > mean(TRUE); sig = one-sided paired t p < 0.05; nan = fewer than "
        f"{tcfg.MIN_EXCEEDANCES} rows above u (the track would report NaN).")
    brng = np.random.default_rng(seed)
    exc = {k: y > u for k, u in thr.items()}
    rows = []
    for n in (1000, 2000, 5000, 10000, 20000, 50000):
        if n > n_rows // 2:
            break
        idx = np.stack([brng.choice(n_rows, n, replace=False) for _ in range(n_boot)])
        for k in ("LIGHT_q", "HEAVY_q", "SCALE_q", "LIGHT_h", "HEAVY_h", "SCALE_h"):
            base = "TRUE_" + k[-1]
            r = {"n": n, "model": k}
            for c_ in TAIL_COLS:
                dd = (sc[k][c_] - sc[base][c_])[idx]
                mu, sd = dd.mean(1), dd.std(1, ddof=1)
                with np.errstate(divide="ignore", invalid="ignore"):
                    p = stats.t.sf(mu / (sd / np.sqrt(n)), n - 1)
                thr_name = next((t for t in exc if f"_{t}" in c_), None)
                nan = exc[thr_name][idx].sum(1) < tcfg.MIN_EXCEEDANCES if thr_name in exc else np.zeros(n_boot, bool)
                r[c_] = f"{(mu > 0).mean():.2f}/{(p < 0.05).mean():.2f}" + (f"/nan{nan.mean():.2f}" if nan.any() else "")
            rows.append(r)
    log("cells: win/sig[/nan fraction]")
    log(pd.DataFrame(rows).set_index(["n", "model"]).to_string())


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n_test", type=int, default=tcfg.N_TEST)
    ap.add_argument("--n_resamples", type=int, default=5)
    ap.add_argument("--context_size", type=int, default=tcfg.CONTEXT_SIZE)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_rows", type=int, default=200_000, help="fresh test rows for the row-level stage")
    ap.add_argument("--stages", default="pipeline,sparse,rows,autorank")
    ap.add_argument("--settings", default=",".join(SETTINGS))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    stages, settings = a.stages.split(","), a.settings.split(",")
    report = open(a.out / "report.txt", "a")

    def log(msg=""):
        print(msg, flush=True)
        report.write(msg + "\n")
        report.flush()

    log(f"\n##### validate_tail_track {time.strftime('%Y-%m-%d %H:%M:%S')} {vars(a)}")
    if "pipeline" in stages:
        t0 = time.perf_counter()
        df = stage_pipeline(a.out / "main", a.n_test, a.n_resamples, a.context_size, a.seed, settings)
        log(f"\npipeline stage took {time.perf_counter() - t0:.0f}s")
        summarize(df, log)
    if "sparse" in stages:
        # n_test = 5 000 with 1 000 training rows: about 5 test rows above max(y_train) per resample.
        df = stage_pipeline(a.out / "sparse", 5000, 3, a.context_size, a.seed, settings[:1])
        cols = [c for c in COLS if c in df]
        log("\n=== Sparse rule: n_test = 5000, NaN count per column over all (model, resample) rows ===")
        log(json.dumps({c: int(df[c].isna().sum()) for c in cols}) + f"  rows: {len(df)}")
    if "rows" in stages:
        for name in settings:
            stage_rows(name, a.n_rows, a.context_size, a.seed, log)
    if "autorank" in stages:
        # autorank needs at least 5 datasets; the by_resample copy treats each (setting, resample) as one.
        by_resample = a.out / "by_resample"
        by_resample.mkdir(exist_ok=True)
        for f in (a.out / "main").glob("*.parquet"):
            d = pd.read_parquet(f)
            d["dataset"] = d["dataset"] + "_d" + d["fold"].astype(int).astype(str)
            d.assign(fold=0).to_parquet(by_resample / f.name)
        for tag, root in (("main", a.out / "main"), ("by_resample", by_resample)):
            res = subprocess.run([sys.executable, "autorank_leaderboard.py", "--output_dir", str(root)],
                                 capture_output=True, text=True)
            (a.out / f"autorank_{tag}.log").write_text(res.stdout + res.stderr)
            log(f"\nautorank on {tag}: exit code {res.returncode}; log: {a.out / f'autorank_{tag}.log'}")
    report.close()


if __name__ == "__main__":
    main()
