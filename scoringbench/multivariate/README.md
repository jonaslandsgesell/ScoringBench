# Multivariate benchmark (d-dimensional targets)

The multivariate benchmark evaluates **purely sample-based** models on
`d`-dimensional targets using proper scoring rules that are estimated directly
from draws (energy score, variogram score, Dawid-Sebastiani), plus a
sample-based highest-density-region (HDR) coverage diagnostic.

In every fold, each target is standardized with the mean and standard deviation
of the training fold, and all models are fit and scored on that scale. Without
it, the energy and variogram scores are dominated by the target with the
largest scale and lose the dependence between targets. A fixed map per target
keeps every score proper (transformation principle, Pic et al. 2025).

Everything lives under `scoringbench/multivariate/`; edit
`scoringbench/multivariate/models.py` (`MODELS`) to add / swap models.

### Direct multivariate model

Besides the `independent` / `copula` / `chained` compositions of per-dimension
samplers, one **native** multivariate sampler models the whole `d`-dim target
block directly (single registry entry, no composition variants):

- **`forest_diffusion`** — Forest-Diffusion / Forest-Flow joint diffusion.
- **`engression_v1_1`** — Engression, a noise-driven network for the joint target,
  trained with the energy score. The benchmark also reports the energy score.
- **`sls_tabicl`** — a sampler induced by Super-Level-Set regression (Braun,
  Jordan & Bach 2026, arXiv:2605.06210; re-implemented, flow-based Mahalanobis
  frontier, `K = 1`, `τ = 0.9`). SLS learns one minimum-volume region; to turn
  it into a law we assume its level sets are density super-level sets (layer
  cake): the score `log G | x` is learned by TabICL on a held-out split and
  draws are uniform on each level-set shell (an exact ellipsoid in the
  volume-preserving flow's latent space, mapped back through the flow).
- **`ngboost_mvn_v0_7`** — NGBoost with a multivariate-normal output: boosted trees
  predict the mean and the Cholesky factor of the precision per row, so the
  covariance varies with `x`. It fits `d(d+3)/2` trees per boosting round.
- **`dspp_gpytorch_v1`** — a multitask Deep Sigma Point Process (Jankowiak,
  Pleiss & Gardner 2020, arXiv:2002.09112; GPyTorch). A two-layer variational GP
  whose predictive law is a mixture of 8 Gaussians; the mixture component is
  shared by all targets, which carries the dependence.
- **`vine_pyvinecopulib_v1_0`** — one nonparametric vine copula on `[Y, X]`
  (`pyvinecopulib`), with `Y` as a self-contained sub-vine. Draws are training
  targets, resampled with weights `c(u_y, u_x) / c(u_y)`.

### Conditional CRPS (cCRPS) — chained and independent models

The `chained` wrapper additionally reports **`conditional_crps`**, a strictly
proper scoring rule for the *joint* law. Using the chain-rule factorization
`p(y|x) = Π_t p(y_{π(t)} | y_{π(<t)}, x)`, cCRPS sums the univariate CRPS of each
sequential conditional, **teacher-forced on the observed earlier targets**:

```
cCRPS(P̂, y | x) = Σ_t CRPS( P̂(y_{π(t)} | y_{π(<t)}, x), y_{π(t)} )
```

Each per-coordinate CRPS is read off the base sampler's piecewise-linear
predictive CDF in **closed form** (no Gaussian assumption, no Monte-Carlo
estimate — the direct analogue of the univariate benchmark's CRPS). Because it
conditions on *observed* targets (available only at scoring time), cCRPS is a
property of the fitted conditionals, not of the emitted sample ensemble, so it is
computed on the wrapper (`.conditional_crps(X, Y)`) rather than in the
sample-based `metrics` module.

Two wrappers expose it, and they are directly comparable (same strictly proper
joint rule, same realized targets, same seeded chain orders — `chain_orders`,
identity plus `CHAINED_N_ORDERS - 1` permutations):

- **`chained`** — the genuine dependence-aware factorization above.
- **`independent`** — its conditionals collapse to the marginals
  (`p(y_k | y_{<t}, x) = p(y_k | x)`), so cCRPS is exactly the **summed marginal
  CRPS** `Σ_k CRPS(F_{Y_k|X}, y_k)` (order-independent, no distributional
  assumption needed — the marginals are genuine conditional CDFs). This is the
  natural baseline: the `independent` − `chained` gap on `conditional_crps` is
  precisely the value of conditioning on previous targets (`cCRPS` ≠ summed
  marginal CRPS for a dependence-aware model; equal, by construction, here).

It is **not** implemented for the copula wrapper, whose conditionals along most
chain orders have no closed form, nor for the native joint samplers
(`forest_diffusion`, `drforest`, `sls_tabicl`,
`engression_v1_1`, `ngboost_mvn_v0_7`, `dspp_gpytorch_v1`,
`vine_pyvinecopulib_v1_0`), which expose no conditional law
given observed targets. The leaderboard ranks `conditional_crps` over `chained` +
`independent`; the other models simply omit the column.

### Conditional scaled CRPS (`conditional_scrps`) — chained and independent models

The CRPS is in the units of its target, so rescaling one target by `c` scales its
cCRPS term by `c`, and the target with the largest scale dominates the sum.
`conditional_scrps` replaces each term with the scaled CRPS of Bolin & Wallin
(2023), oriented as a loss:

```
SCRPS(F, y) = E|X − y| / E|X − X'| + ½ log E|X − X'|
```

The SCRPS is strictly proper on forecasts whose mean exists. Rescaling a target
by `c` shifts the SCRPS of every forecast by the same `½ log c`, so the
differences between models do not depend on the scale of any target. It is
computed in closed form on the same piecewise-linear CDF as the cCRPS, reported
by the same wrappers, and can be negative.

### HDR coverage (`coverage_{20,40,60,80,90,95}`) — all models

The multivariate analogue of central-interval coverage, computed from the draws
alone, so every model reports it. For each test row, the draws are
standardized per coordinate and split in half with a fixed seeded permutation.
A Gaussian KDE with Scott's bandwidth is fitted on one half and evaluated on
the other half and on the observation `y`. `y` lies inside the level-τ
highest-density region (HDR) if its estimated density is at least the
(1−τ)-quantile of the held-out draws' densities. `coverage_τ` is the fraction of
test rows covered.

- **Valid in any dimension.** Under a calibrated forecast, `y` and the
  held-out draws are exchangeable, so coverage is nominal for any `d` and any
  bandwidth. The KDE only shapes the regions; it is never assumed to be the
  true density.
- **Multimodal-aware.** HDRs can be disconnected. An observation in the empty
  gap between two predicted modes counts as *outside*, whereas a center-outward
  or elliptical region would call it central.
- **A diagnostic, not a scoring rule.** Values are raw fractions with nominal
  value τ. Like the univariate `coverage_*` columns, the leaderboard ranks
  `|coverage_τ − τ|` (`absolute_marginal_coverage_error_τ`) and their mean over
  the six levels (`mean_absolute_marginal_coverage_error`). Coverage above τ
  means the predictive is too wide; coverage below τ means it is too narrow
  or misplaced.
- **Cheap.** A full fold (600 rows × 600 draws) takes about 0.1 s on CPU, around
  1% of the energy/variogram scoring time.

## Dataset sources (`--source`)

The multivariate targets come from interchangeable **sources**, selected
with `--source`. They return the same `(X, Y)` contract (`Y` has columns
`target_0 .. target_{d-1}`, `target_0` first), so every downstream step
(scoring, aggregation, leaderboard) is identical regardless of source.

| `--source` | How the `d` targets are built |
| --- | --- |
| `scoringbench` | **Default:** real multi-target datasets from the [`multitarget_datasets`](https://github.com/jonaslandsgesell/multitarget_datasets) git submodule (`scoringbench/multivariate/multitarget_datasets`) whose `description.json` has `has_conditional_multitarget_dependence: true` — the dataset repository's model-free KCI + residual distance-correlation screen over all targets. Only the i.i.d. collection (`data/`) is used: the repository's experimental non-i.i.d. datasets (`dependent_datasets/`, group labels or a creator-prescribed split) are not loaded, so every dataset is cross-validated with a shuffled `KFold`. |
| `promoted_scoringbench` | Univariate ScoringBench datasets with the most conditionally dependent features promoted to targets (`scripts/promote_targets`). |
| `synthetic` | Nonlinear conditional means plus feature-independent, jointly sampled R-vine residuals (see below). |

```bash
# Core benchmark on the KCI-flagged multitarget_datasets (default; needs the submodule:
#   git submodule update --init scoringbench/multivariate/multitarget_datasets   (git-lfs required))
python run_bench_regression_multivariate.py --source scoringbench --target_dim 2 --sample_size 3000

# Synthetic random-vine datasets
python run_bench_regression_multivariate.py --source synthetic
```

The output directory name is **prefixed with the source** so runs from different
sources never collide:

```text
output_multivariate_{source}_d{d}_n{sample_size}/
```

`--dataset_index` selects a stable candidate index (useful for SLURM arrays).
The fixed curation holdout is excluded from every training and test fold.

## Synthetic source: randomized R-vines

The generator follows the model-randomization design in
[Nagler, Schellhase and Czado (2017), Section 4.1](https://arxiv.org/html/1701.00845v2#S4.SS1),
using Vatter's suggested direct uniform R-vine structure sampling and
normal-quantile transformation. It uses
[`pyvinecopulib`](https://github.com/vinecopulib/pyvinecopulib) for vine
construction and sampling.

For each dataset, draw one vine over the `target_dim` residual variables,
independently of the standard-normal features `X`. Apply `norm.ppf` to the
vine samples, clipping uniforms to `[1e-12, 1 - 1e-12]` to keep values finite.
The targets, named `target_0 .. target_{d-1}`, are always generated as

$$Y_k = \sqrt{0.6}\,f_k(X) + \sqrt{0.4}\,\varepsilon_k.$$

Each randomized mean uses 12 symmetrized ridge terms and 6 product terms on
up to 3 randomly selected features. It satisfies `f_k(X) = f_k(-X)`, so its
population linear projection is constant under the normal feature distribution.
A fixed, independent 2048-row calibration sample approximately standardizes
each function; its definition never depends on the evaluation batch. Nonlinear
means are unconditional, with no enable/disable option.

The residuals have standard-normal margins and a **target-only** copula,
independent of `X`. Consequently the same nontrivial copula remains in `Y | X`.
This preserves what a joint model can learn that an independent model cannot;
strong dependence in a single vine over both `X` and `Y` would not ensure this.

The three scenarios use strong dependence with three family regimes:

| Factor | Choices |
| ------ | ------- |
| Dependence strength | `strong`: absolute tau drawn from `Beta(5, 5)` |
| `tail` families | Student-t with 4 degrees of freedom, Clayton, Gumbel, equally likely per edge |
| `no_tail` families | Gaussian or Frank, equally likely per edge |
| `mixed` families | Choose tail/no-tail with probability 1/2, then uniformly within that group |

Every edge receives an independently drawn strength and sign. Clayton and
Gumbel use uniformly sampled rotations of 0, 90, 180 or 270 degrees. The
absolute tau is `min(beta_draw, SYNTHETIC_TAU_UPPER) * SYNTHETIC_DECAY**level`,
where tree levels start at **one**. Defaults are `SYNTHETIC_TAU_UPPER=1.0` and
`SYNTHETIC_DECAY=0.8`, giving a first-tree expected absolute tau of 0.40.
There is no positive tau floor; higher trees can approach independence.
Parameters are bounded by the numerical limits of the selected library family.
The randomization follows the paper's strong-dependence scenarios; the nonlinear
regression construction above is an additional benchmark design choice.

The `SYNTHETIC_*` settings in `scoringbench/multivariate/config.py` control the
suite. The default **100** datasets per `(d, n)` shape are balanced across the
three scenarios (33 or 34 replicates each). Each replicate draws a new structure
and edge parameters; the model stays fixed for all observations in that dataset.
Independent seeded streams separate structure, families, strengths, rotations,
features, mean functions and residual observations. Changing the observation count or expanding the suite does
not change an existing replicate's generating model.

These are randomized parametric simplified-vine scenarios, not guarantees that
one fitted estimator always wins. Tests check nonlinear held-out predictability,
the residual copula's invariance to feature count, and better joint scores for
the true copula than for independently shuffled forecasts with identical
marginals, alongside determinism and artifact round trips. Point scores alone
cannot reward correct dependence when the marginal means are identical.

### Reproducibility: frozen artifacts, generated explicitly (no on-the-fly fallback)

To stay reproducible across `numpy` / `pyvinecopulib` versions (whose RNG
streams are not guaranteed stable), the generated arrays are **frozen as
committed parquet artifacts**, with a `manifest.json` recording the generating
parameters, the nonlinear mean specification, the complete realized residual
vine and its signed edge taus, each
artifact's `sha256`, and the library versions used.

Artifacts are **scoped by shape** into a per-`(d, n)` subfolder so that
different `target_dim` / `sample_size` sweeps never collide (each subfolder
carries its own manifest):

```
datasets/synthetic/
  d3_n1000/
    syn_tail_strong_d3_r0_{hash}.parquet
    ... (SYNTHETIC_N_DATASETS datasets across three scenarios)
    manifest.json
  d2_n3000/
    ...
```

**Loading never regenerates on the fly.** It reads those exact bytes (and
verifies the manifest, configuration, `sha256`, shape and columns). If the artifact for the
requested `(d, n)` shape is **missing**, the loader raises `FileNotFoundError`
telling you to generate it explicitly — this guarantees results always come from
the committed, version-pinned bytes rather than a silent, possibly drifted
regeneration.

So before running `--source synthetic` with a given `--target-dim d` /
`--sample-size n`, generate that shape once:

```bash
# writes datasets/synthetic/d{d}_n{n}/*.parquet + manifest.json
PYTHONPATH=. python scripts/generate_synthetic.py --target-dim 3 --sample-size 1000
python run_bench_regression_multivariate.py --source synthetic --target_dim 3 --sample_size 1000
```

Run the generator without shape arguments to use the benchmark's configured
defaults. Use `--force` only to explicitly replace an existing frozen set.

Dataset hashes include the sampling design and nonlinear mean settings, so
changed generators do not reuse cached dataset identities. When changing the
generator, use a fresh benchmark `--output_dir` as well: existing aggregates
and raw results belong to the previous datasets and must not be mixed in.

> The parquet artifacts are binary and can grow with `d` / `n`; if you track
> them in git, add them to **git-LFS** (e.g. `git lfs track
> "datasets/synthetic/**/*.parquet"`) and keep the `manifest.json` files off LFS
> so their diffs stay readable.

## Running the multivariate benchmark

```bash
# 5-fold CV, native candidates, defaults (d=2, sample_size=3000)
python run_bench_regression_multivariate.py

# Fast smoke test (2-fold CV)
python run_bench_regression_multivariate.py --lite

# Choose the target dimension d and the per-dataset sample size
python run_bench_regression_multivariate.py --target_dim 3 --sample_size 3000

# Run a single dataset (e.g. for SLURM array jobs)
python run_bench_regression_multivariate.py --dataset_index 0

# Pick the dataset source (native core vs synthetic random vines)
python run_bench_regression_multivariate.py --source synthetic

# Explicit output directory (overrides the default naming)
python run_bench_regression_multivariate.py --output_dir my_results/
```

By default the results are written to a folder whose name **encodes the source,
the target dimension `d`, and the sample size**, so different source / `d` /
sample-size sweeps never overwrite each other:

```text
output_multivariate_{source}_kci_dcorr_scale_v1_d{d}_n{sample_size}/
```

Raw per-dataset per-model Parquet files use the same layout as the univariate
benchmark: `{output_dir}/raw/{model_name}/{dataset_name}.parquet`.

## Analyzing the multivariate results

The multivariate output is 1:1 compatible with `aggregate_datasets.py` and
`autorank_leaderboard.py` — just point them at the multivariate output folder:

```bash
# Aggregate raw per-dataset files into per-model files (optional; the
# leaderboard script also aggregates automatically)
python aggregate_datasets.py \
    --raw_dir output_multivariate_d3_n3000/raw \
    --out_dir output_multivariate_d3_n3000

# Statistical rankings + critical-difference diagrams over all multivariate
# scoring rules (energy_score_beta_*, variogram_score_p_*, dawid_sebastiani,
# conditional_crps for the chained models, and the HDR coverage errors, ...)
python autorank_leaderboard.py --output_dir output_multivariate_d3_n3000
```
