# ScoringBench tail track (`--track tailbench`)

The main ScoringBench track scores the whole predictive distribution. This track asks one narrower question: **given n training rows, does a model predict tail events beyond what those rows can show, at levels where the test set can check the answer?**

```bash
# all 10 tail datasets, the default model line-up (config.MODELS), n = 1000 training rows, 5 resamples
python run_bench_regression.py --track tailbench --context_size 1000
python run_bench_regression.py --track tailbench --lite            # 2 resamples, 5 000 test rows
python run_bench_regression.py --track tailbench --models tabpfn_v3_5 catboost_quantile
sbatch run_benchmark_tail.sbatch                       # one SLURM task per dataset
bash scripts/fetch_tail_zero_inflated.sh                           # once: builds datasets 5 to 9

# rank with the normal leaderboard script
python autorank_leaderboard.py --output_dir output/output_tail_conditional_univariate_d1_n1000
```

Results go to `output/output_tail_conditional_univariate_d1_n{n}/raw/{model}/{dataset}.parquet`, one row per (model, resample), with the resample index in `fold`. This is the main track's layout, so `autorank_leaderboard.py` ranks every tail score as it ranks the main-track scores. The leaderboard excludes the conditional tail index because it has no preferred direction. Every column that looks at one tail says which: `_right` for the tail above the threshold, `_left` for the tail below it.

![How the tail track works: small training sets, a large fixed test set, tail events beyond the training range](figures/how_it_works.png)

The blue band in the right panel is a pointwise 90% band for the survival curve of a random n-row sample, with the test set standing in for the truth: n·Ŝ_n(y) ~ Binomial(n, S(y)). Below S ≈ 1/n a sample curve is either 0 or at least 1/n, so it says almost nothing there. A model sees one noisy small sample and must place mass where the sample cannot show it.

## Why a separate track

In the main track, each fold has about 2 400 training and 600 test rows. The chance that a test row lies above the training max is about 1/2 401, so a fold has about 0.25 such rows. The main track therefore cannot test what a model predicts beyond its training range; its right-tail weighted CRPS scores the upper body of the distribution.

This track turns the ratio around: a small training set (n = 500, 1 000 or 10 000 rows) and 50 000 test rows. With n = 1 000, about 50 test rows lie above the training max in expectation.

## Design

| setting | value | where |
|---|---|---|
| candidates | 5 OpenML regression datasets with ≥ 160 000 rows: Allstate claims, Twitter buzz, NYC taxi tips, UK air PM10, airline departure delay (signed) | `config.DATASETS` 0–4 |
| zero-inflated candidates | 5 claim and damage datasets of TabArena v0.2 from public sources, 68–96% zeros: NOAA storm event damage (NCEI), French motor personal line freMPL5–9 (CASdatasets), pricing games 2017 (CASdatasets) and 2016 (freakonometrics), Australian vehicle insurance 2004–05 (CRAN insuranceData). Built with [data-foundry](https://github.com/TabArena/data-foundry) by `scripts/fetch_tail_zero_inflated.sh`; the target is data-foundry's (often a claim cost per year of exposure), the exposure weight is not used | `config.DATASETS` 5–9 |
| dropped columns | target leaks (taxi `total_amount`) and free-text ids | `config.DATASETS` |
| tail check | conditional regression screen (see below) | `.claude/skills/add-tail-dataset` |
| test set | 50 000 rows, fixed per dataset by a seeded permutation; never in any training set | `--n_test` |
| training set | n rows drawn from the other rows, one fresh resample per `fold` | `--context_size`, `--n_resamples` (5) |
| models | `tabpfn_v4_api`, `tabpfn_v3_5`, `tabiclv2`, `catboost_quantile`, `ngboost_gaussian`, `causilo_v1_5`, `kumo_tabular_large`; any `MODELS` key works | `config.MODELS`, `--models` |
| prediction | the model's own `predict_distribution`, one call for all test rows; scored in chunks of 2 000 rows | `config.SCORE_CHUNK` |

### Conditional tail screen

Run the dataset screen independently from the repository root. It uses the target
and covariates only. It needs no benchmark predictions, model API keys or paper files.
The benchmark and leaderboard do not invoke the screen or read its output.

```bash
# Prepare the five TabArena datasets once, then generate Table 1 for all ten datasets.
bash scripts/fetch_tail_zero_inflated.sh
python -m scoringbench.univariate.tail.screen

# Screen one new dataset in a separate output directory.
python -m scoringbench.univariate.tail.screen --openml_id 42571 --output_dir output/check_openml
python -m scoringbench.univariate.tail.screen --parquet data/x.parquet --target_col target --output_dir output/check_x
```

The default output directory is `output/tail_screen`. The file `refit_intervals.csv` contains
the estimates, intervals, hurdle indicator, eligible counts and descriptive screen status.
The LaTeX table `dataset_table.tex` references the paper's equation and appendix labels.
Use `--drop` to remove target leaks. Use `--dataset_index 2 5` for a subset of registered datasets.

For parallel refits, run disjoint ranges in the same output directory. Draw 0 is the point
estimate. Draws 1 through 199 are bootstrap refits. The stop index is exclusive.

```bash
python -m scoringbench.univariate.tail.screen --dataset_index 2 --draw_range 0 100 --output_dir output/check_nyc
python -m scoringbench.univariate.tail.screen --dataset_index 2 --draw_range 100 200 --output_dir output/check_nyc
python -m scoringbench.univariate.tail.screen --dataset_index 2 --summarize --output_dir output/check_nyc
```

Use a fresh directory when changing the input data or model specification.
The summary rejects missing or duplicate draws. The default benchmark always covers all ten datasets.

The conditional tail index estimate $\widehat{\xi}$ in Equation (2) averages over
$m$ eligible validation rows. Let $\hat q_{a,i}$ be the fitted conditional quantile
at level $a$ for row $i$ after sorting the three predictions within that row.

$$
\widehat{\xi} = \frac{1}{m}\sum_{i=1}^{m}
\log_2\left(\frac{\hat q_{0.9975,i}-\hat q_{0.995,i}}
{\hat q_{0.995,i}-\hat q_{0.99,i}}\right).
\tag{2}
$$

Pooled Pickands can mistake scale variation across covariates for heavy conditional tails.
[Regression Pickands](https://arxiv.org/pdf/1612.06850#page=16) averages fitted quantiles
before computing the log spacing ratio, while Equation (2) averages the row-wise log ratios.

A permutation with seed 0 reserves 50,000 rows for linear quantile regression and 10,000
disjoint validation rows. On the remaining rows, fit two HistGradientBoostingRegressor
models with quantile loss at 95% and 99% and random state 0. Standardize their predictions
using regression-sample means and standard deviations. Fit linear quantile regressions with
an intercept at 99%, 99.5% and 99.75%. All 10,000 validation rows enter
Equation (2) for unstarred datasets. Neither fit uses validation targets.

**Hurdle correction for zero inflation.** The eight datasets marked \* have at least 1% exact zeros and use a
[hurdle model](https://pmc.ncbi.nlm.nih.gov/articles/PMC9640181/) to supply the quantiles
in Equation (2). Estimate $p_i=P(Y>0\mid X=x_i)$ with a histogram gradient boosting
classifier on all boosting rows. Fit the severity boosters and linear quantile regressions
on log positive outcomes only. For $a\leq 1-\hat p_i$, set $\hat q_{a,i}=0$.
Otherwise interpolate the predicted log severity quantiles at $1-(1-a)/\hat p_i$
and exponentiate. For example, a zero probability of 0.5 maps the full 99th percentile
to the 98th percentile among positive outcomes. Keep rows with one zero quantile.
Require $\hat p_i>0.005$ so the upper two quantiles are positive.
For signed targets the offset includes all nonpositive outcomes. If the first quantile
could be nonpositive, distinguish negative values from zeros with a classifier fitted on
nonpositive training rows. Exclude rows with estimated negative probability at least 0.99.
Select the model type before resampling. The 1% rule is separate from the training-sample
threshold for the atom Brier and log scores.

Resample all rows independently within each split, including zeros. In each of 199 draws,
refit all models and recompute the eligible validation rows. For the nominal 90% interval
take ranks 10 and 190. Place undefined draws at the adverse extreme for each endpoint.
HEAVY labels a positive lower bound without multiplicity adjustment. This is a descriptive
filter at fixed quantile levels. It assumes independent rows and does not establish a
positive limiting tail index. The screen does not restrict the benchmark.

| dataset | Conditional tail index $\widehat{\xi}$ | 90% interval | undefined draws |
|---|---:|---:|---:|
| allstate_claims_severity | 0.004 | [-0.433, 0.359] | 0 |
| buzz_in_social_media_twitter\* | 0.683 | [0.023, 0.742] | 0 |
| nyc_taxi_green_tip\* | 0.709 | [0.354, 0.988] | 0 |
| ukair_pm10 | 0.368 | [-0.139, 0.615] | 0 |
| airlines_departure_delay\* | 0.154 | [-0.037, 0.306] | 0 |
| noaa_storm_events_damage\* | 0.989 | [0.828, 1.178] | 0 |
| frempl_french_motor_personal_line\* | 0.836 | [0.623, 0.997] | 0 |
| pricing_game_2017_french_mtpl\* | 0.005 | [-0.057, 0.262] | 0 |
| pricing_game_2016_french_fleet\* | 0.368 | [0.370, 0.542] | 0 |
| australian_vehicle_insurance_2004_2005\* | 0.953 | [0.840, 1.070] | 1 |

New runs store the same row-wise average of forecast indices as `conditional_xi_right`.
A tie makes this diagnostic undefined. The leaderboard excludes it.
Archived `pareto_logs_right` values used the marginal forecast mixture. Keep those runs separate from conditional scores. Aggregates cannot recover the row assignments.

Thresholds come from the training rows of each resample only, and are the same for every model. Each is named `<side>_<u>`:
- `right_q99` = q0.99(y_train): about 1% of the test rows lie above it. Scored and diagnosed.
- `right_cond` = u(x): a q0.95 gradient-boosting fit to the training rows, shifted by the 0.95-quantile of its 5-fold out-of-fold residuals (conformalized quantile regression, Romano, Patterson & Candès, 2019). About 5% of the test rows lie above it. Without the shift, 12–14% did. Scored only.
- `left_q01` = q0.01(y_train) and `left_cond` = the same construction at q = 0.05: the mirror images for the tail below u.

A threshold score is set to NaN for a resample when fewer than 20 test rows lie beyond that threshold (`config.MIN_EXCEEDANCES`), `fz0_right` when fewer than 20 lie above `right_q99`, and `fz0_left` when fewer than 20 lie below `left_q01`. The leaderboard then leaves that dataset out of that score for every model.

The track reuses the main track's code: `datasets.load_dataset`, the wrappers and `DistributionPrediction`, `cv.run_fold` (imputation, categorical handling, timing, error records), `discreteness.target_discreteness`, `results.save_fold_parquet` and resume.

## The scoring rules

![The two tail scores: twCRPS and FZ0](figures/scoring_rules.png)

Each is computed on every test row. The scores are proper (or, for the mean, strictly consistent) and lower is better. The rows marked as diagnostics are not scores.

| column | rule | view of the prediction | source |
|---|---|---|---|
| `twcrps_right_q99`, `twcrps_right_cond` | threshold-weighted CRPS, indicator weight, tail above u | native (like `crps`) | Gneiting & Ranjan (2011) |
| `twcrps_right_q99_smooth` | threshold-weighted CRPS, weight Φ((z − u)/σ) at u = q0.99 | native | Gneiting & Ranjan (2011); weight from Lerch et al. (2017, §2.4) |
| `twcrts_right_q99`, `twcrts_right_cond` | threshold-weighted CRTS at α = 1.01, indicator weight | native | Gneiting & Raftery (2007, eq. 49), Gneiting & Ranjan (2011) |
| `fz0_right` | FZ0 score of (VaR, ES) at τ = 0.99 | native | Fissler & Ziegel (2016); Patton, Ziegel & Chen (2019) |
| `twcrps_left_q01`, `twcrps_left_cond`, `twcrps_left_q01_smooth`, `twcrts_left_q01`, `twcrts_left_cond`, `fz0_left` | the same for the tail below u: thresholds q0.01 and u(x) at 0.05, (VaR, ES) at 0.01 | native | as for the right tail |
| `brier_atom`, `log_atom` | multiclass Brier and log score of the forecast mass on the point masses of the training targets (see below) | native | Brier (1950); Good (1952); Gneiting & Raftery (2007) |
| `crps` | the main track's CRPS, as a bulk guardrail | native | Matheson & Winkler (1976); Gneiting & Raftery (2007) |
| `crts_alpha_1.01` | the main track's CRTS at α = 1.01, unweighted | native (main track padding) | Gneiting & Raftery (2007, eqs. 12 and 49) |
| `tweedie_p0`, `tweedie_p1.2`, `tweedie_p1.5`, `tweedie_p1.8` | Tweedie deviance of the predicted mean (scoring function for the mean, see below) | the wrapper's `mean` | Jørgensen (1997); consistency: Gneiting (2011) |
| `one_minus_gini`, `one_minus_cpa` | 1 − Gini score and 1 − coefficient of predictive ability of the predicted mean (rank diagnostics, not scoring functions) | the wrapper's `mean` | Wüthrich (2023), Brauer & Wüthrich (2025); Gneiting & Walz (2022) |
| `tailcal_occurrence_<side>_<u>`, `tailcal_severity_<side>_<u>` | occurrence and severity tail calibration errors at `right_q99` and `left_q01` (not proper scores, see below) | native | Allen, Koh, Segers & Ziegel (2025) |
| `pareto_logs_right` | Row-wise Pareto log loss for strict exceedances at a shared threshold | native, Pareto pieces in the tail | Conditional adaptation of Bladt & Øhlenschlæger (2026) |
| `owcrps_right` | outcome-weighted CRPS: CRPS of each row's forecast law of Y/t given Y > t, on the rows above t = Y_(N−k) (proper, blind to P(Y > t)) | native, Pareto pieces in the tail | Holzmann & Klar (2017, Thm. 3(i), eq. 11); Bladt & Øhlenschlæger (2026, Remarks 3.1 and 3.2) |
| `owcrps_brier_right` | `owcrps_right` plus the Brier score of the forecast P(Y > t) on every row (strictly locally proper) | native, Pareto pieces in the tail | Holzmann & Klar (2017, Thm. 3(ii), eq. 12) |

**Threshold-weighted CRPS** (Gneiting & Ranjan, 2011):

    twCRPS(F, y) = ∫ (F(z) − 1{y ≤ z})² 1{z > u} dz

This equals the CRPS of max(Y, u) at max(y, u). In the text below, the rules are written for the right tail. It is computed exactly on the native piecewise-linear CDF, atoms included; with u = −∞ it reproduces the main track's `crps` (tested). It is in units of y, so a large miss on a large extreme costs more.

Why the weight does not grow with z: a weight that grows into the tail, for example w(z) = z, makes the score infinite for heavy-tailed outcomes. Brehmer & Strokorb (2019) show that no weight lets an expected score detect the tail index.

**Smooth weight.** With the indicator weight, forecasts that agree above u cannot be told apart, whatever they do below u. Lerch et al. (2017, §2.4) therefore suggest a CDF-based weight such as w(z) = Φ((z − u)/σ). `twcrps_right_q99_smooth` uses it at u = q0.99, with σ = q0.99 − q0.95 of the training targets, a tail width in units of y. On each linear piece of F the integrand is a quadratic times Φ. Above u + 8σ the weight is 1 to within 10⁻¹⁵ and the indicator twCRPS is used; below u − 8σ the weight is dropped. In between, flat pieces use the closed-form antiderivative and steep, short pieces an 8-point Gauss–Legendre rule, because the closed form cancels badly for steep pieces. It matches numerical integration, also with narrow bins far from u, and reproduces `twcrps_right_q99` as σ → 0 (tested). The choice of σ is a convention; Allen (2023, §4.1) calls it "somewhat arbitrary".

**CRTS at α = 1.01** (Gneiting & Raftery, 2007). The main track's continuous ranked Tsallis score, at its order closest to the log score (α = 2 is the CRPS). It is built like the CRPS: a proper score for the binary event {y ≤ z} is integrated over all thresholds z, which keeps it proper (Gneiting & Raftery, 2007, eq. 49; Matheson & Winkler, 1976). The binary score comes from the Savage representation (Gneiting & Raftery, 2007, eq. 12) with the convex function G(p) = (p^α + (1 − p)^α − 1) / (α(α − 1)), which is −1/α times the Tsallis (1988) entropy of order α of the pair (p, 1 − p). Written as a loss, with F the forecast CDF:

    CRTS_α(F, y) = ∫ d_α(1{y ≤ z}, F(z)) dz,   d_α(q, p) = Σ_{(q,p), (1−q,1−p)} [q^α − α q p^(α−1) + (α − 1) p^α] / (α(α − 1))

d_α is the Bregman divergence of G. At α = 2 it is (q − p)², so CRTS_2 = CRPS; as α → 1 it tends to the Kullback–Leibler divergence, which gives the continuous ranked logarithmic score (CRLS), the exceedance probability score of Juutilainen et al. (2012). The integrand is about p^α/α, so it is close to linear in small CDF errors; the twCRPS and CRPS are quadratic in them. A test row outside the forecast's support costs 1/(α − 1) = 100 per unit length. It is not weighted. `compute_crts` returns one mean per call, so the column holds that mean on every row of a chunk.

![CRTS against CRPS on a body error and two tail errors](figures/crts_tail_weight.png)

The figure compares the two scores on a known truth (Student t, ν = 3) and three wrong forecasts: the truth shifted by 0.3 (a), and two forecasts equal to the truth up to q0.99 with a tail that is too light or too heavy (b). Panel c gives each forecast's expected penalty, computed exactly, relative to the penalty of the shift. CRPS charges the tail errors about 1/1000 of the shift: an error of ε in a tail probability costs it about ε² per unit length. CRTS at α = 1.01 charges them about a third of the shift, because the cost is about linear in ε. It penalizes a too-heavy tail as much as a too-light one. The linear cost has a price for very heavy tails. Let P(Y > y) fall like y^(−a), and let a forecast's tail fall like y^(−b):
- The expected score of even the true forecast is infinite for a ≤ 1, for CRTS and CRPS alike: an outcome far out is missed at every threshold below it.
- Rankings use score differences, and the expected difference between two forecasts is finite when min(a, b) · min(α, 2) > 1: for CRPS down to a > 1/2, for CRTS at α = 1.01 only above about 0.99.
- Below that, a forecast whose tail index is at most 1/min(α, 2) scores +∞ on every row. If the truth has such a tail, a wrong forecast with a lighter tail beats it on every row; on a finite grid the gap grows with the grid's end.
- Above it, the mean difference may still converge slowly: its variance is finite only for a(2α − 1) > 2, i.e. a > 1.96 at α = 1.01 and a > 2/3 for CRPS.

A simulation with a Pareto truth shows all four (figure in [CRTS under very heavy tails](#crts-under-very-heavy-tails); sample means up to 10⁶ rows, 5 seeds; production `compute_crts` agrees with direct integration to about 1e-6). Damage and claim amounts can have a ≤ 2, so on such datasets read CRTS differences with care. This is in expectation: a test set shows the tail only where it has outcomes, so with 50 000 test rows the differences come from levels down to about 1e-4.

**Threshold-weighted CRTS** (`twcrts_<side>_<u>`). The CRTS integrand d_α with the indicator weight of the twCRPS:

    twCRTS_α(F, y) = ∫ d_α(1{y ≤ z}, F(z)) 1{z > u} dz,   α = 1.01

Integrating a proper binary score over thresholds with a nonnegative weight gives a proper score (Gneiting & Raftery, 2007, eq. 49); the indicator weight is that of Gneiting & Ranjan (2011). It is exact on the native piecewise-linear CDF. With u = −∞ it reproduces `crts_alpha_1.01`, and at α = 2 it equals `twcrps` (tested, also against numerical integration). As with CRTS, a test row beyond the forecast's support costs 1/(α − 1) = 100 per unit length, and the heavy-tail caveats above apply.

**FZ0 for (VaR, ES)** (Fissler & Ziegel, 2016; Patton, Ziegel & Chen, 2019). This scores two numbers, v = VaR_0.99 and e = ES_0.99 = E[Y | Y > v], not a density:

    FZ0(v, e, y) = 1{y > v}(y − v) / ((1 − τ) e) + v/e + log e − 1

ES alone is not elicitable; the pair (VaR, ES) is. FZ0 needs e > 0, so it is applied to y + c, with c = max(0, −min y_train) + 0.1 · std(y_train). Both v and e come from the native view.

**The left tail.** Every left-tail column is the right-tail rule applied to the reflected forecast: Y → −Y, so the edges become −edges in reverse order and u becomes −u. `twcrps_left` is then ∫ (F(z) − 1{y ≤ z})² 1{z < u} dz, the CRPS of min(Y, u) (tested against numerical integration), and `fz0_left` scores the 0.01-quantile and the mean below it. The left smooth weight is Φ((u − z)/σ) with σ = q0.05 − q0.01.

**Atoms.** On a zero-inflated target the left tail is a point mass, not a tail: q0.01 = q0.05 = min y_train = 0, no test row lies below u, and the left columns are NaN. A CRPS-type integral cannot see an atom anyway, because a single point has no length; it sees only how F rises next to it. Atoms are therefore scored on their own, wherever they lie:
- An atom is a training value a that at least 5% of the training targets equal (`config.ATOM_MIN_SHARE`). Its interval is [a − d, a + d], with d half the gap from a to the nearest other training value.
- The forecast probability of an interval is the predictive mass on it, F(a + d) − F(a − d): a jump of the CDF and mass smeared next to a both count.
- The K atom intervals and "elsewhere" are the K + 1 classes of one categorical outcome. `brier_atom` = Σ_k (P_k − 1{y in class k})², the multiclass Brier score; `log_atom` = −log P of the observed class. Both are proper for the vector (P_1, …, P_K, P_elsewhere).
- They are NaN when the training targets have no atom. P of the observed class is clipped to at least 10⁻⁶, so a forecast without mass there costs log 10⁶ instead of infinity.

These columns show whether a predictive distribution forms the atoms: a bar distribution spreads an atom over the bins next to it, a quantile head can put many levels exactly on it.

**What the representation limits.** All scores read the `DistributionPrediction` a wrapper returns, as in the main track. A quantile model has no mass beyond max(y_train, its last quantile); TabPFN's bar distribution has none beyond its outer border. twCRPS and FZ0 charge such a forecast in units of y. This is the forecast as stated, but part of it comes from how ScoringBench turns quantiles into a distribution.

**Why there is no censored log score or censored DPD score.** The censored likelihood score (CSL) of Diks, Panchenko & van Dijk (2011) is the usual density-based tail score, and a censored DPD score is its bounded version. An earlier version of the track used censored DPD with β = 0.01. It was dropped for these reasons:
- *Density scores need a density in the tail, and quantile models do not give one.* Beyond a model's outermost quantile, the density is an assumption of the converter, not of the model. Bracher et al. (2021, Discussion) say of log scores built from quantile forecasts: there "is no easily justifiable way of approximating the logarithmic score, as the analyst necessarily has to make strong assumptions on the tail behaviour of the forecast".
- *The regularity conditions fail.* Lerch et al. (2017, §2.4): the indicator weight "might result in violations of the regularity conditions for the CL and CSL scoring rule, unless all predictive densities considered are strictly positive". A quantile model's density is zero beyond its support.
- *β = 0.01 behaves like the log score.* The score is proper (censoring keeps propriety, de Punder et al., Theorem 1) and finite, but a test row beyond the support costs about 1 + 1/β ≈ 101, against model differences of a few units. A few such rows decide a dataset. On simulated data with a known law, the score ranked a quantile model with a wrong heavy tail above the true law.
- *A larger β does not help much.* It lowers the miss penalty, but the score still reads the converter's tail and adds little over twCRPS, the censored CRPS (de Punder et al., Example 4).
- Allen (2023, §3.1) recommends weighted CRPS over weighted log scores when the density has to be estimated.

## The predicted mean: Tweedie scores, Gini and CPA

Pricing and reserving use the mean of the forecast, not the full distribution. Three columns look at the wrapper's `mean` μ alone, over all test rows.

**Tweedie deviance (scoring function).** For power p, with 1 < p < 2:

    d_p(y, μ) = 2 [ y^(2−p) / ((1−p)(2−p)) − y μ^(1−p) / (1−p) + μ^(2−p) / (2−p) ],

and d_0(y, μ) = (y − μ)² for p = 0. It is a Bregman score, so it is strictly consistent for the mean: the true conditional mean has the lowest expected score, for every p (Gneiting, 2011). The track reports p = 0, 1.2, 1.5, 1.8. Powers 1 < p < 2 are the compound Poisson–Gamma family: they allow y = 0, so they fit the zero-inflated claim datasets. A larger p puts less weight on errors at large μ. These powers need y ≥ 0 and μ > 0: they are NaN on a dataset with a negative target, and μ is floored at 10⁻³ · mean(|y_train|). `tweedie_p0` is defined on every dataset. Tested against `sklearn.metrics.mean_tweedie_deviance`.

**Gini score (diagnostic, not a scoring function).** The normalized area between the cumulative accuracy profile (CAP) of μ and the diagonal, divided by the same area for the order of y itself (Wüthrich, 2023; Brauer & Wüthrich, 2025, eq. 3.13). Sort the test rows by μ in decreasing order and set C_i = Σ_{j≤i} y_[j] / Σ y. The area is the trapezoid area under C minus 1/2. Ties in μ take the mean of the best and the worst order of y inside the tie (Brauer & Wüthrich, 2025, eq. 3.11); they show that aggregating tied rows favors coarse models. 1 is the order of y, 0 a constant prediction. Stored as `one_minus_gini`, so 0 is best. Needs y ≥ 0. Equivalent form (tested): Gini = cov(y, rank(μ)) / cov(y, rank(y)), with mid-ranks; for binary y it is 2·AUC − 1.

**Coefficient of predictive ability, CPA (diagnostic, not a scoring function).** Gneiting & Walz (2022), Theorem 2:

    CPA = ½ ( cov(cl(y), rank(μ)) / cov(cl(y), rank(y)) + 1 ),

with mid-ranks and cl(y) the index of y among its sorted unique values. CPA is the area under the universal ROC curve: a weighted mean of the AUCs of all binary problems {y ≥ z}. It equals the AUC for binary y and (Spearman ρ + 1)/2 without ties. 1/2 is a constant prediction. Stored as `one_minus_cpa`, so 0 is best. The tests check the binary AUC, Spearman, the pairwise form (their Theorem 1) and their Table 1 Gaussian values 0.893, 0.741, 0.596.

**Why Gini and CPA are not scores.** Both depend only on the order of μ: any strictly increasing transform of μ leaves them unchanged, so a mean that is 10 times too low scores the same as the true mean. Wüthrich (2023) shows that the Gini index is not strictly consistent in general, so maximizing it can select the wrong model. It becomes strictly consistent only among auto-calibrated models, μ = E[Y | μ]. They are reported to show how well a model orders the risks; the Tweedie deviance decides which mean is better.

## Tail calibration diagnostics

Scores rank models; they do not say how a model is wrong in the tail. The track therefore follows the tail calibration framework of Allen, Koh, Segers & Ziegel, *Tail calibration of probabilistic forecasts*, JASA 120(552), 2796–2808 (2025), doi:10.1080/01621459.2025.2506194, arXiv:2407.03167. They split tail calibration into two parts (their Definition 4, eqs. 5 and 6): **occurrence**, whether exceedances of u happen as often as predicted, and **severity**, whether the forecast law of the excess above u matches the outcomes. The track checks both at u = q0.99 on the right and u = q0.01 on the left (on the reflected forecast). For the right tail:
- **Occurrence ratio** (their eq. 11) = (test rows above u) / Σ (1 − F(u)) over all test rows. 1 is calibrated. Above 1, the model predicts too few exceedances; infinite means it puts no mass above u at all.
- **Severity**: for the rows above u, the excess PIT (F(y) − F(u)) / (1 − F(u)) (their eq. 3 and Sec. 4.1) is uniform when severity is calibrated. A forecast with no mass above u gets excess PIT 1. Allen et al. plot it as a pp-plot and test it with a Kolmogorov–Smirnov test (Sec. 5); the track keeps the KS distance.

Each resample gives two calibration errors per threshold, which the leaderboard ranks like the main track's `amce`. Both are 0 when calibrated and lie in [0, 1]. Mapping the ratio to an error is the track's convention, not the paper's:
- `tailcal_occurrence_<side>_<u>` = |O − E| / (O + E) = tanh(|log(O/E)| / 2), with O the observed and E the predicted number of exceedances, so O/E is the occurrence ratio. It is 1 for a model with no mass above u.
- `tailcal_severity_<side>_<u>` = the KS distance of the excess PITs from uniform.

They are NaN when fewer than 20 test rows lie beyond u. They are not proper scores: for miscalibrated forecasts the framework "does not allow for comparison between different forecasts" (Allen et al. 2025, Sec. 6), and the climatological forecast is calibrated too. Read their ranks next to twCRPS and FZ0, not instead of them.

`autorank_leaderboard.py` ranks them like the scores.

## Scores on the upper order statistics

**Punchline: change what is scored, not the score.** Brehmer & Strokorb (2019) forbid separating tail indices by the expected score of a forecast F on an outcome Y: there the tail index is a max-functional of F, and a forecast with the wrong index can come arbitrarily close to the optimal score (see [below](#why-it-scores-finite-levels-and-not-the-tail-index)). Bladt & Øhlenschlæger (2026) score something else: the normalized exceedances Y_(N−i+1) / Y_(N−k). As the threshold rises, their law converges to a Pareto law fixed by the tail index alone. In that limit the tail index is no longer a max-functional of the forecast; it is **the parameter of the law being scored**. A strictly proper score then separates it: on a compact set of candidate indices, every index at least δ away from the truth has an expected score bounded away from the optimum (their Sec. 3). The price is that this holds only in the limit (k → ∞, k/N → 0, i.i.d. data in the Fréchet domain). At finite k it is an estimate with bias and variance, like the Hill estimator, which is exactly the log-score optimum (their Remark 4.9). So it does not contradict "not elicitable": it is the "not elicitable, but estimable" route, with a score on top.

What the paper finds:
- **Consistency and asymptotic normality** of the empirical score (1/k) Σ S(F, Y_(N−i+1)/Y_(N−k)), from residual estimation theory (Segers, 2001). This gives confidence intervals for score differences between two candidate indices.
- **Score-optimal tail-index estimators are consistent.** The log score gives the Hill estimator. Energy-score estimators have about the same bias and variance as Hill (their Table 1, Fréchet, n = 10⁴, γ from 0.33 to 1.33).
- **Ranking needs a large sample.** With true γ = 1 and Pareto candidates γ ∈ {0.8, 1, 1.2, 1.5}, the log score picks the true index reliably at n = 10⁵, for Fréchet data at every k/n and for Burr data only at small k/n. At n = 10³ and 10⁴ it often prefers 0.8 or 1.2 (their Figs. 1–2). Pre-asymptotic (non-Pareto) tails need smaller k/n.
- **Scale heterogeneity barely matters.** Multiplying each observation by a scale in [1, 2] (a trend or a periodic pattern, a stand-in for covariates) changes the score curves little (Sec. 5.2). The theory does not cover this case.
- **Read the score over a stable range of k, not at one k.** On the USAutoBI bodily injury claims (n = 1 340) they average over k = 10 to n/10: γ = 0.8 and 1 tie for first, then 1.3, 0.5, 0.3. Split by attorney involvement, claims without an attorney favor γ = 0.5, a lighter tail.

How the track uses it: Bladt & Øhlenschlæger score a tail model on the normalized upper order statistics of the sample, Y_(N−i+1) / Y_(N−k) for i = 1..k, with a proper score against the model's tail law above Y_(N−k). The track follows them on the right tail, at k = N · {0.001, 0.002, 0.005, 0.01} (`BO_K_FRACTIONS`), and reports the mean over these k. With N = 50 000 test rows that is k = 50 to 500. The threshold t = Y_(N−k) is the (k+1)-th largest test outcome, and t > 0 is required.

- `pareto_logs_right` uses each forecast's own survival function Sᵢ at the shared positive threshold t.
  For each yᵢ > t, compute γᵢ = ∫ₜ^∞ Sᵢ(z) dz/z divided by Sᵢ(t). This is the forecast mean of log(Y/t) given Xᵢ and Y > t.
  Score log γᵢ + (1 + 1/γᵢ) log(yᵢ/t). Average over strict exceedances, then over thresholds.
  Skip thresholds with no strict exceedances. Use the existing floor γ = 0.001, including when a forecast has no support above t.
  In a hurdle forecast the positive probability multiplies both terms in the ratio and cancels. No quantile offset is needed here.
  Use the Brier component of `owcrps_brier_right` to assess exceedance probabilities.
- `owcrps_right` is their second choice: the forecast's own tail above t, F^t, scored with the CRPS (Remark 3.2). It is the finite-threshold variant: it compares forecasts at the level t, so the punchline above does not apply to it. It is a finite-level target like twCRPS. See the next paragraphs for what it can and cannot see.
- `owcrps_brier_right` adds the missing piece, see below.

**Outcome weighting versus threshold weighting.** Both put the weight w = 1{· > t} on the tail, in different places:
- *Threshold-weighted* CRPS (Gneiting & Ranjan, 2011), the track's `twcrps`: the weight sits inside the integral, ∫ (F(z) − 1{y ≤ z})² w(z) dz. Every row is scored, with the forecast F itself.
- *Outcome-weighted* CRPS (Holzmann & Klar, 2017, Thm. 3(i), eq. 11): the weight sits on the outcome, and the forecast is first conditioned on the weighted region: owCRPS(F, y) = w(y) · CRPS(F_w, y), with F_w the law of Y given Y > t. Rows with y ≤ t score 0 for every forecast. The name "outcome-weighted" is from later work (Allen, 2023); Holzmann & Klar write wCRPS.

Weighting the outcome alone would be improper (the forecaster's dilemma). Conditioning the forecast on the same region makes it proper, but only *proportionally locally proper* (Holzmann & Klar, Thm. 1 and 3(i)): F_w depends on F above t only up to a constant. So owCRPS cannot see P(Y > t). A forecast with the right shape above t but twice the exceedance probability, or half, gets the true forecast's expected score. `test_only_the_brier_term_sees_the_exceedance_probability` checks this.

**The fix: add a score for P(Y > t).** Holzmann & Klar (Thm. 2 and 3(ii)) add a strictly proper score s for the binary outcome 1{y > t} with the forecast probability P_F(Y > t), on every row. The sum is *strictly locally proper*: its expected score is optimal only if F is right on the whole region above t, both shape and mass. With the Brier score their eq. (12) reads

    wsCRPS(F, y; t) = 1{y > t} [F(t)² + CRPS(F_t, y)] + 1{y ≤ t} (1 − F(t))²

`owcrps_brier_right` is this score, with the CRPS term on the y/t scale as in Bladt & Øhlenschlæger. The two terms then have different units, but scaling one term by a positive constant that is the same for every model keeps propriety. With the log score in place of the Brier score, the same construction gives the censored likelihood of Diks et al. (2011) (Holzmann & Klar, Example 3). For a one-sided weight 1{z > t}, the threshold-weighted CRPS is itself strictly locally proper (their Thm. 4).

Both CRPS columns divide by the number of exceedances. That number is the same for every model, so it keeps propriety and makes each k weigh alike in the mean over k.

**The tail is read with Pareto pieces.** The native view is a histogram with uniform density inside each bin. In the tail, where bins span e.g. q0.995 to q0.999, that density puts extra mass at the far end of the bin. All three columns read S = 1 − F between two positive edges as a Pareto piece, S ∝ x^(−g), fitted to S at the two edges. The quantiles at the edges are unchanged. On the synthetic GPD(0.5) case, the true law's Hill functional is 0.51; the uniform-density histogram gives 0.58, the Pareto pieces 0.51. Below the first positive edge and in the last bin the histogram is kept.

**Caveats.**
- [Bladt & Øhlenschlæger, Remark 8 of the preprint](https://arxiv.org/pdf/2603.24122#page=12) exclude covariate-dependent forecasts from their asymptotic theory. For fixed t and X, expected Pareto loss given an exceedance is minimized at the true conditional mean log excess subject to the floor. This does not establish full-distribution propriety or the same asymptotics for random order thresholds.
- The CRPS of F^t has a finite mean only for γ < 1, and its test-set mean is asymptotically normal only for γ < 1/2. NOAA storm damage (ξ ≈ 1.45) and Australian vehicle insurance (ξ ≈ 1.05) are outside both; on these two read `owcrps_right` and `owcrps_brier_right` with care.
- Estimates at small k can vary substantially between samples. Compare models on the same test rows.
- They are scores for γ and for the law above a random t, not for the whole forecast. Read them next to twCRPS, not instead of it.

## Why it scores finite levels and not the tail index

**Asymptotic tail properties cannot be scored.** Brehmer & Strokorb (2019) call tail functionals such as the tail index, the extreme value index and the upper endpoint "max-functionals". They show that a non-constant max-functional is not elicitable. Their Theorem 5.4:
- Take any proper scoring rule S and any forecast G.
- For every ε > 0 there is a forecast F_ε that is not tail-equivalent to G, for example one with a heavier tail.
- Its expected score is within ε of G's.

This holds for weighted rules too, and generalizes the result of Taillardat et al. (2019) for the threshold-weighted CRPS. So no expected score, the ones here included, can certify that a model has the right tail index.

**What can be scored are finite-level tail targets.** Brehmer & Strokorb name high quantiles and Expected Shortfall as tail properties "less extreme" than max-functionals. The track scores only targets of this kind:
- exceedance probabilities and the conditional law above a fixed u, up to where the test set has outcomes;
- (VaR, ES) at 0.99, which are jointly elicitable.

The conditional Pareto score targets the mean log excess at a finite threshold. It does not identify a limiting tail index.

**Not elicitable does not mean not estimable.** Non-elicitability says only that no scoring function is minimized in expectation by the true tail index. It does not forbid a plug-in estimator that converges to it:
- The Hill (1975) and Pickands (1975) estimators read the tail index from upper order statistics, or from a predictive distribution's quantiles at levels 1 − k/n, 1 − 2k/n, 1 − 4k/n. They converge in probability as n → ∞, k → ∞, k/n → 0. The Pickands estimator uses three upper quantiles at tail probabilities s, s/2, s/4: ξ̂ = log₂[(Q(1−s/4) − Q(1−s/2)) / (Q(1−s/2) − Q(1−s))]. It covers every sign of the index: heavy, exponential and bounded tails.
- What fails is the comparison. For two models, or two plug-in estimators, with tail indices ξ̂₁ and ξ̂₂, no mean score on test outcomes tells which one is closer to the truth.
- An elicitable quantity built from the estimate can still be ranked. A mean that extrapolates the tail with ξ̂ is a mean forecast, so a Bregman score such as the Tweedie deviance ranks it. The same holds for a high quantile (pinball loss) or for (VaR, ES) together (Fissler & Ziegel, 2016). The score then ranks the mean, quantile or (VaR, ES) forecast, not ξ̂ itself.

**The test set must not be filtered.** The forecaster's dilemma (Lerch et al., 2017): scoring forecasts only where an extreme happened makes the score improper. It then rewards a forecaster who always predicts extremes. The proper alternatives are weighted scores on all outcomes: the censored likelihood (Diks et al., 2011) and the threshold-weighted CRPS (Gneiting & Ranjan, 2011).

**What "extrapolation" means here.** The track does not test asymptotics. It tests whether a model, given n rows, puts the right mass beyond the range those n rows resolve, at levels the 50 000 test rows can check: up to about 1/50 000.

## Relation to the m-out-of-n bootstrap and subsampling

Drawing n ≪ N rows and checking against the larger rest of the data is the same move as the m-out-of-n bootstrap and subsampling in extreme-value statistics.

**The literature.**
- The ordinary bootstrap resamples n out of n. It fails for the sample maximum and other extremes, because a resample cannot go beyond the sample's own max. Bickel & Freedman (1981) give the extremum example; Bickel, Götze & van Zwet (1997) review the failures.
- Resampling m = o(n) observations fixes this. With replacement it works in all known realistic cases of bootstrap failure; without replacement it works to first order (Bickel, Götze & van Zwet, 1997). Swanepoel (1986) gives conditions for the maximum.
- Subsampling without replacement (Politis & Romano, 1994) gives valid confidence regions whenever the normalized statistic has a limit law, with m → ∞ and m/n → 0.
- Bickel & Sakov (2008) choose m from the data and apply it to confidence bounds for extrema.
- In tail-index estimation, Danielsson, de Haan, Peng & de Vries (2001) and Gomes & Oliveira (2001) use a subsample bootstrap to choose the number of upper order statistics.

**What the track shares.** A training set of n rows is a subsample; the other rows act as the population. As in the m-out-of-n bootstrap, a small subsample is what makes the extremes testable: the population has values far beyond the subsample's max, while a full-size sample has nothing beyond its own.

**Where it differs.**
- *Goal.* The m-out-of-n bootstrap estimates the sampling law of a statistic. The track evaluates a predictor: fit on the subsample, score on held-out rows. No rescaling by a convergence rate is needed, because the score is computed directly on data.
- *Held-out rows.* The 50 000 test rows are disjoint from every training set. The bootstrap resamples the one sample it also evaluates on.
- *The m/N condition still matters, for two reasons:*
  - Resamples overlap. Two resamples share a fraction n/N of their rows, where N is the pool size (at least 110 000 rows here). At n ≤ 1 000 that is below 1%, so the 5 resamples are close to independent.
  - The test set must reach far beyond the training set. With 50 000 test rows, the test tail goes 100× past the training set's 1/n at n = 500, but only 5× at n = 10 000.

## Code

| file | content |
|---|---|
| `config.py` | datasets, sizes, the default model line-up |
| `metrics.py` | `orient` (the reflection for the left tail), `twcrps`, `twcrps_smooth`, `twcrts`, `tail_calibration`, `relative_error`, `calibration_errors`, `survival_log_integral`, `mixture_hill`, `pareto_log_loss`, `excess_crps`, `exceedance_brier`, `var_es`, `fz0`, `main_track_crts`, `atom_scores`, `tail_scores`, `tweedie_deviance`, `gini`, `cpa`, `mean_scores` |
| `runner.py` | split, resamples, thresholds, one prediction per model scored in chunks, resume |
| `figures.py` | the three figures above (`python -m scoringbench.univariate.tail.figures`) |
| `scripts/tail_marginal_ecdf.py` | marginal tail calibration plot: test 1 − ECDF against 1 − ECDF of one predictive sample per test row. `sample --dataset_index i --output_dir DIR` (one dataset, resample 0), then `plot --output_dir DIR` |
| `scripts/fetch_tail_zero_inflated.sh`, `scripts/export_data_foundry_tail.py` | download, build and export the zero-inflated datasets to `data/tail_zero_inflated/` |
| `scripts/tail_crts_heavy_tails.py` | the figure in [CRTS under very heavy tails](#crts-under-very-heavy-tails): Pareto simulations, exact expected gaps and production `compute_crts` |
| `tests/univariate/test_tail_metrics.py` | quadrature checks (twCRPS with indicator and smooth weight, right and left tail; twCRTS), agreement with `crps`, the order-statistic integrals and the Pareto log score, atom scores, closed forms, calibration, row slicing; Tweedie against sklearn, Gini and CPA against AUC, Spearman, the pairwise form and Gneiting & Walz Table 1 |

The track grew out of TailBench, a standalone benchmark of TabPFN v4 against v3.5 on the same datasets, which also has a synthetic suite with known tails; that suite is not ported here.

## CRTS under very heavy tails

![CRTS and very heavy tails](figures/crts_heavy_tails.png)

Simulated data from a Pareto law, P(Y > y) = y^(−a). Panels a and b show what the tail index a means: a straight line of slope −a on log-log axes, and a typical largest value among n rows that grows like n^(1/a) (about 42 for a = 3 and about 1.2 million for a = 0.8, at 50 000 rows). Panel c shows for which a a ranking by the mean score gap works, for CRPS and for CRTS at α = 1.01. Panels d to f show one case from each zone, with a wrong model against the true one: at a = 3 the mean gap reaches its exact value; at a = 1 it is still about 4× too large after 10⁶ rows; at a = 0.8 the production `compute_crts` scores the true model worse than a wrong model with a lighter tail, and more so the wider the grid.

## References

- Allen, S., Koh, J., Segers, J. & Ziegel, J. (2025). Tail calibration of probabilistic forecasts. *J. Amer. Statist. Assoc.* 120(552), 2796–2808. doi:10.1080/01621459.2025.2506194; arXiv:2407.03167.
- Allen, S. (2023). Weighted scoringRules: emphasising particular outcomes when evaluating probabilistic forecasts. arXiv:2305.07312.
- Bickel, P. & Freedman, D. (1981). Some asymptotic theory for the bootstrap. *Ann. Statist.* 9, 1196–1217.
- Bickel, P., Götze, F. & van Zwet, W. (1997). Resampling fewer than n observations: gains, losses, and remedies for losses. *Statist. Sinica* 7, 1–31.
- Bickel, P. & Sakov, A. (2008). On the choice of m in the m out of n bootstrap and confidence bounds for extrema. *Statist. Sinica* 18, 967–985.
- Bladt, M. & Øhlenschlæger, C. (2026). Scoring rules with normalized upper order statistics for tail inference. *ASTIN Bulletin*. doi:10.1017/asb.2026.10119.
- Bracher, J., Ray, E., Gneiting, T. & Reich, N. (2021). Evaluating epidemic forecasts in an interval format. *PLoS Comput. Biol.* 17(2), e1008618.
- Brauer, A. & Wüthrich, M. (2025). Gini score under ties and case weights. arXiv:2511.15446.
- Brehmer, J. & Strokorb, K. (2019). Why scoring functions cannot assess tail properties. *Electron. J. Statist.* 13(2), 4015–4034.
- Brier, G. (1950). Verification of forecasts expressed in terms of probability. *Monthly Weather Review* 78, 1–3.
- Danielsson, J., de Haan, L., Peng, L. & de Vries, C. (2001). Using a bootstrap method to choose the sample fraction in tail index estimation. *J. Multivariate Anal.* 76, 226–248.
- de Punder, R., Diks, C., Laeven, R. & van Dijk, D. (2023, rev. 2025). Localizing strictly proper scoring rules. Tinbergen Institute DP 2023-084/III; JASA (2026), doi:10.1080/01621459.2025.2576189.
- Diks, C., Panchenko, V. & van Dijk, D. (2011). Likelihood-based scoring rules for comparing density forecasts in tails. *J. Econometrics* 163, 215–230.
- Fissler, T. & Ziegel, J. (2016). Higher order elicitability and Osband's principle. *Ann. Statist.* 44, 1680–1707.
- Gneiting, T. (2011). Making and evaluating point forecasts. *JASA* 106, 746–762.
- Gneiting, T. & Raftery, A. (2007). Strictly proper scoring rules, prediction, and estimation. *JASA* 102, 359–378.
- Gneiting, T. & Ranjan, R. (2011). Comparing density forecasts using threshold- and quantile-weighted scoring rules. *JBES* 29, 411–422.
- Gneiting, T. & Walz, E.-M. (2022). Receiver operating characteristic (ROC) movies, universal ROC (UROC) curves, and coefficient of predictive ability (CPA). *Machine Learning*, doi:10.1007/s10994-021-06114-3.
- Gomes, M. I. & Oliveira, O. (2001). The bootstrap methodology in statistics of extremes: choice of the optimal sample fraction. *Extremes* 4, 331–358.
- Good, I. J. (1952). Rational decisions. *J. Roy. Statist. Soc. B* 14, 107–114.
- Hill, B. (1975). A simple general approach to inference about the tail of a distribution. *Ann. Statist.* 3, 1163–1174.
- Holzmann, H. & Klar, B. (2017). Focusing on regions of interest in forecast evaluation. *Ann. Appl. Statist.* 11(4), 2404–2431.
- Jørgensen, B. (1997). *The Theory of Dispersion Models*. Chapman & Hall.
- Juutilainen, I., Tamminen, S. & Röning, J. (2012). Exceedance probability score: a novel measure for comparing probabilistic predictions. *J. Stat. Theory Pract.* 6(3), 452–467.
- Lerch, S., Thorarinsdottir, T., Ravazzolo, F. & Gneiting, T. (2017). Forecaster's dilemma: extreme events and forecast evaluation. *Statist. Sci.* 32, 106–127.
- Matheson, J. & Winkler, R. (1976). Scoring rules for continuous probability distributions. *Management Science* 22, 1087–1096.
- Patton, A., Ziegel, J. & Chen, R. (2019). Dynamic semiparametric models for expected shortfall (and Value-at-Risk). *J. Econometrics* 211, 388–413.
- Pickands, J. (1975). Statistical inference using extreme order statistics. *Ann. Statist.* 3, 119–131.
- Politis, D. & Romano, J. (1994). Large sample confidence regions based on subsamples under minimal assumptions. *Ann. Statist.* 22, 2031–2050.
- Romano, Y., Patterson, E. & Candès, E. (2019). Conformalized quantile regression. *NeurIPS* 32.
- Segers, J. (2001). Residual estimators. *J. Statist. Plann. Inference* 98, 15–27.
- Segers, J. (2005). Generalized Pickands estimators for the extreme value index. *J. Statist. Plann. Inference* 128, 381–396.
- Swanepoel, J. (1986). m out of n bootstrap for the maximum; cited via later reviews, not read directly.
- Taillardat, M. et al. (2019). Result that the weighted CRPS cannot detect tail non-equivalence; cited as Brehmer & Strokorb cite it, not read directly.
- Tsallis, C. (1988). Possible generalization of Boltzmann–Gibbs statistics. *J. Stat. Phys.* 52, 479–487.
- Wüthrich, M. (2023). Model selection with Gini indices under auto-calibration. *European Actuarial Journal*; arXiv:2207.14372.
