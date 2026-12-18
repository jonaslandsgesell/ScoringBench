# ScoringBench tail track (`--track tailbench`)

The main ScoringBench track scores the whole predictive distribution. This track asks one narrower question: **given n training rows, does a model predict tail events beyond what those rows can show, at levels where the test set can check the answer?**

```bash
# all 8 tail datasets, the default model line-up (config.MODELS), n = 1000 training rows, 10 draws
python run_bench_regression.py --track tailbench --context_size 1000
python run_bench_regression.py --track tailbench --lite            # 2 draws, 5 000 test rows
python run_bench_regression.py --track tailbench --models tabpfn_v3_5 catboost_quantile
sbatch --array=0-7 run_benchmark_tail.sbatch                       # one SLURM task per dataset

# rank with the normal leaderboard script
python autorank_leaderboard.py --output_dir output/output_tail_univariate_d1_n1000
```

Results go to `output/output_tail_univariate_d1_n{n}/raw/{model}/{dataset}.parquet`, one row per (model, draw), with the draw index in `fold`. This is the main track's layout, so `autorank_leaderboard.py` ranks every tail score as it ranks the main-track scores. Lower is better for every tail score.

![How the tail track works: small training sets, a large fixed test set, tail events beyond the training range](figures/how_it_works.png)

The blue band in the right panel is a pointwise 90% band for the survival curve of a random n-row sample, with the test set standing in for the truth: n·Ŝ_n(y) ~ Binomial(n, S(y)). Below S ≈ 1/n a sample curve is either 0 or at least 1/n, so it says almost nothing there. A model sees one noisy small sample and must place mass where the sample cannot show it.

## Why a separate track

In the main track, each fold has about 2 400 training and 600 test rows. The chance that a test row lies above the training max is about 1/2 401, so a fold has about 0.25 such rows. The main track therefore cannot test what a model predicts beyond its training range; its right-tail weighted CRPS scores the upper body of the distribution.

This track turns the ratio around: a small training set (n = 500, 1 000 or 10 000 rows) and 50 000 test rows. With n = 1 000, about 50 test rows lie above the training max in expectation.

## Design

| setting | value | where |
|---|---|---|
| datasets | 8 OpenML regression datasets with heavy upper tails and ≥ 160 000 rows: Allstate claims, SGEMM GPU kernel runtime, Rossmann store sales, Twitter buzz, NYC taxi tips, medical charges, UK air PM10, airline departure delay (signed) | `config.DATASETS` |
| dropped columns | target leaks (SGEMM repeat runs, taxi `total_amount`, medical `Average_Medicare_Payments`) and free-text ids | `config.DATASETS` |
| test set | 50 000 rows, fixed per dataset by a seeded permutation; never in any training set | `--n_test` |
| training set | n rows drawn from the other rows, one fresh draw per `fold` | `--context_size`, `--n_draws` (10) |
| models | `tabpfn_v4_api`, `tabpfn_v3_5`, `tabiclv2`, `catboost_quantile`, `ngboost_gaussian`; any `MODELS` key works | `config.MODELS`, `--models` |
| prediction | the model's own `predict_distribution`, one call for all test rows; scored in chunks of 2 000 rows | `config.SCORE_CHUNK` |

Thresholds come from the training rows of each draw only, and are the same for every model:
- u = q0.99(y_train): about 1% of the test rows lie above it. Scored and diagnosed.
- u(x), named `cond`: a q0.95 gradient-boosting fit to the training rows, shifted by the 0.95-quantile of its 5-fold out-of-fold residuals (conformalized quantile regression). About 5% of the test rows lie above it. Without the shift, 12–14% did. Scored and diagnosed.
- u = max(y_train): no training row lies above it. Diagnosed only, not scored (see below).

A threshold score is set to NaN for a draw when fewer than 20 test rows lie above that threshold (`config.MIN_EXCEEDANCES`). The leaderboard then leaves that dataset out of that score for every model.

The track reuses the main track's code: `datasets.load_dataset`, the wrappers and `DistributionPrediction`, `cv.run_fold` (imputation, categorical handling, timing, error records), `discreteness.target_discreteness`, `results.save_fold_parquet` and resume.

## The scoring rules

![The two tail scores: twCRPS and FZ0](figures/scoring_rules.png)

All are proper, and each is computed on every test row. Lower is better.

| column | rule | view of the prediction |
|---|---|---|
| `twcrps_q99`, `twcrps_cond` | threshold-weighted CRPS, indicator weight | native (like `crps`) |
| `twcrps_q99_smooth` | threshold-weighted CRPS, weight Φ((z − u)/σ) at u = q0.99 | native |
| `fz0` | FZ0 score of (VaR, ES) at τ = 0.99 | native |
| `crps` | the main track's CRPS, as a bulk guardrail | native |
| `crts_alpha_1.01` | the main track's CRTS at α = 1.01, unweighted | native (main track padding) |
| `tailcal_occ_<u>`, `tailcal_ks_<u>` | tail calibration errors at u = q99, cond, max (not proper scores, see below) | native |

**Threshold-weighted CRPS** (Gneiting & Ranjan, 2011):

    twCRPS(F, y) = ∫ (F(z) − 1{y ≤ z})² 1{z > u} dz

This equals the CRPS of max(Y, u) at max(y, u). It is computed exactly on the native piecewise-linear CDF, atoms included; with u = −∞ it reproduces the main track's `crps` (tested). It is in units of y, so a large miss on a large extreme costs more.

Why the weight does not grow with z: a weight that grows into the tail, for example w(z) = z, makes the score infinite for heavy-tailed outcomes. Brehmer & Strokorb (2019) show that no weight lets an expected score detect the tail index.

**Smooth weight.** With the indicator weight, forecasts that agree above u cannot be told apart, whatever they do below u. Lerch et al. (2017, §2.4) therefore suggest a CDF-based weight such as w(z) = Φ((z − u)/σ). `twcrps_q99_smooth` uses it at u = q0.99, with σ = q0.99 − q0.95 of the training targets, a tail width in units of y. On each linear piece of F the integrand is a quadratic times Φ. Above u + 8σ the weight is 1 to within 10⁻¹⁵ and the indicator twCRPS is used; below u − 8σ the weight is dropped. In between, flat pieces use the closed-form antiderivative and steep, short pieces an 8-point Gauss–Legendre rule, because the closed form cancels badly for steep pieces. It matches numerical integration, also with narrow bins far from u, and reproduces `twcrps_q99` as σ → 0 (tested). The choice of σ is a convention; Allen (2023, §4.1) calls it "somewhat arbitrary".

**Why there is no `twcrps_max`.** At u = max(y_train) about 50 of the 50 000 test rows lie above u. For the other rows the score is ∫_u^∞ (1 − F)² dz, which does not depend on y and is lower for a lighter tail. Lerch et al. (2017, §3.4) show the limit case: for a threshold above all outcomes, the scores "are solely determined by the respective tail probabilities, with the lighter tailed forecast distribution receiving the better score". In an earlier run this score was the only tail score without a significant omnibus test. The max threshold is kept for the calibration diagnostics, which ask the direct question: does the model put the right mass beyond its training range?

**CRTS at α = 1.01.** The main track's continuous ranked Tsallis score, at its order closest to the log score (α = 2 is the CRPS). The integrand is about p^α/α, so it is close to linear in small CDF errors; the twCRPS and CRPS are quadratic in them. A test row outside the forecast's support costs 1/(α − 1) = 100 per unit length. It is not weighted. `compute_crts` returns one mean per call, so the column holds that mean on every row of a chunk.

**FZ0 for (VaR, ES)** (Fissler & Ziegel, 2016; Patton, Ziegel & Chen, 2019). This scores two numbers, v = VaR_0.99 and e = ES_0.99 = E[Y | Y > v], not a density:

    FZ0(v, e, y) = 1{y > v}(y − v) / ((1 − τ) e) + v/e + log e − 1

ES alone is not elicitable; the pair (VaR, ES) is. FZ0 needs e > 0, so it is applied to y + c, with c = max(0, −min y_train) + 0.1 · std(y_train). Both v and e come from the native view.

**What the representation limits.** All scores read the `DistributionPrediction` a wrapper returns, as in the main track. A quantile model has no mass beyond max(y_train, its last quantile); TabPFN's bar distribution has none beyond its outer border. twCRPS and FZ0 charge such a forecast in units of y. This is the forecast as stated, but part of it comes from how ScoringBench turns quantiles into a distribution.

**Why there is no censored log score or censored DPD score.** The censored likelihood score (CSL) of Diks, Panchenko & van Dijk (2011) is the usual density-based tail score, and a censored DPD score is its bounded version. An earlier version of the track used censored DPD with β = 0.01. It was dropped for these reasons:
- *Density scores need a density in the tail, and quantile models do not give one.* Beyond a model's outermost quantile, the density is an assumption of the converter, not of the model. Bracher et al. (2021, Discussion) say of log scores built from quantile forecasts: there "is no easily justifiable way of approximating the logarithmic score, as the analyst necessarily has to make strong assumptions on the tail behaviour of the forecast".
- *The regularity conditions fail.* Lerch et al. (2017, §2.4): the indicator weight "might result in violations of the regularity conditions for the CL and CSL scoring rule, unless all predictive densities considered are strictly positive". A quantile model's density is zero beyond its support.
- *β = 0.01 behaves like the log score.* The score is proper (censoring keeps propriety, de Punder et al., Theorem 1) and finite, but a test row beyond the support costs about 1 + 1/β ≈ 101, against model differences of a few units. A few such rows decide a dataset. On simulated data with a known law, the score ranked a quantile model with a wrong heavy tail above the true law.
- *A larger β does not help much.* It lowers the miss penalty, but the score still reads the converter's tail and adds little over twCRPS, the censored CRPS (de Punder et al., Example 4).
- Allen (2023, §3.1) recommends weighted CRPS over weighted log scores when the density has to be estimated.

## Tail calibration diagnostics

Scores rank models; they do not say how a model is wrong in the tail. The track therefore also records the two tail calibration diagnostics of Allen, Koh, Segers & Ziegel (2025), at u = q0.99, u(x) and max(y_train):
- **Occurrence ratio** = (test rows above u) / Σ (1 − F(u)) over all test rows. 1 is calibrated. Above 1, the model predicts too few exceedances; infinite means it puts no mass above u at all.
- **Severity**: for the rows above u, the excess PIT (F(y) − F(u)) / (1 − F(u)) should be uniform. The report gives its Kolmogorov–Smirnov distance from uniform. A forecast with no mass above u gets excess PIT 1.

Each draw gives two calibration errors per threshold, which the leaderboard ranks like the main track's `amce`. Both are 0 when calibrated and lie in [0, 1]:
- `tailcal_occ_<u>` = |O − E| / (O + E) = tanh(|log(O/E)| / 2), with O the observed and E the predicted number of exceedances. It is 1 for a model with no mass above u.
- `tailcal_ks_<u>` = the KS distance of the excess PITs from uniform.

They are NaN when fewer than 20 test rows lie above u. They are not proper scores: tail calibration "does not allow for comparison" of miscalibrated forecasts (Allen et al. 2025, §6), and the climatological forecast is calibrated too. Read their ranks next to twCRPS and FZ0, not instead of them. Calibration at u = max(y_train) is ranked, but no score is (see below).

The raw counts and PITs are stored per draw in the JSON column `tail_calibration`. The pooled report

    python -m scoringbench.univariate.tail.calibration --output_dir output/output_tail_univariate_d1_n1000

writes `figures/tail_calibration.csv` and `figures/tail_calibration.png` (draws pooled per model and dataset).

## Why it scores finite levels and not the tail index

**Asymptotic tail properties cannot be scored.** Brehmer & Strokorb (2019) call tail functionals such as the tail index, the extreme value index and the upper endpoint "max-functionals". They show that a non-constant max-functional is not elicitable. Their Theorem 5.4:
- Take any proper scoring rule S and any forecast G.
- For every ε > 0 there is a forecast F_ε that is not tail-equivalent to G, for example one with a heavier tail.
- Its expected score is within ε of G's.

This holds for weighted rules too, and generalizes the result of Taillardat et al. (2019) for the threshold-weighted CRPS. So no expected score, the ones here included, can certify that a model has the right tail index.

**What can be scored are finite-level tail targets.** Brehmer & Strokorb name high quantiles and Expected Shortfall as tail properties "less extreme" than max-functionals. The track scores only targets of this kind:
- exceedance probabilities and the conditional law above a fixed u, up to where the test set has outcomes;
- (VaR, ES) at 0.99, which are jointly elicitable.

The paper does not prescribe this design. It is our reading of where its negative result stops.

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
  - Draws overlap. Two draws share a fraction n/N of their rows, where N is the pool size (at least 110 000 rows here). At n ≤ 1 000 that is below 1%, so the 10 draws are close to independent.
  - The test set must reach far beyond the training set. With 50 000 test rows, the test tail goes 100× past the training set's 1/n at n = 500, but only 5× at n = 10 000. At n = 10 000 a draw has about 5 test rows above the training max, so the max-threshold diagnostics are noisy there.

## Code

| file | content |
|---|---|
| `config.py` | datasets, sizes, the default model line-up |
| `metrics.py` | `twcrps`, `twcrps_smooth`, `tail_calibration`, `calibration_errors`, `var_es`, `fz0`, `main_track_crts`, `tail_scores` |
| `calibration.py` | the tail calibration report (table and figure) |
| `runner.py` | split, draws, thresholds, one prediction per model scored in chunks, resume |
| `figures.py` | the two figures above (`python -m scoringbench.univariate.tail.figures`) |
| `scripts/tail_marginal_ecdf.py` | marginal tail calibration plot: test 1 − ECDF against 1 − ECDF of one predictive sample per test row. `sample --dataset_index i --output_dir DIR` (one dataset, draw 0), then `plot --output_dir DIR` |
| `tests/univariate/test_tail_metrics.py` | quadrature checks (indicator and smooth weight), agreement with `crps`, closed forms, calibration, row slicing |

The track grew out of TailBench, a standalone benchmark of TabPFN v4 against v3.5 on the same datasets, which also has a synthetic suite with known tails; that suite is not ported here.

## References

- Allen, S., Koh, J., Segers, J. & Ziegel, J. (2025). Tail calibration of probabilistic forecasts. *JASA*; arXiv:2407.03167.
- Allen, S. (2023). Weighted scoringRules: emphasising particular outcomes when evaluating probabilistic forecasts. arXiv:2305.07312.
- Bickel, P. & Freedman, D. (1981). Some asymptotic theory for the bootstrap. *Ann. Statist.* 9, 1196–1217.
- Bickel, P., Götze, F. & van Zwet, W. (1997). Resampling fewer than n observations: gains, losses, and remedies for losses. *Statist. Sinica* 7, 1–31.
- Bickel, P. & Sakov, A. (2008). On the choice of m in the m out of n bootstrap and confidence bounds for extrema. *Statist. Sinica* 18, 967–985.
- Bracher, J., Ray, E., Gneiting, T. & Reich, N. (2021). Evaluating epidemic forecasts in an interval format. *PLoS Comput. Biol.* 17(2), e1008618.
- Brehmer, J. & Strokorb, K. (2019). Why scoring functions cannot assess tail properties. *Electron. J. Statist.* 13(2), 4015–4034.
- Danielsson, J., de Haan, L., Peng, L. & de Vries, C. (2001). Using a bootstrap method to choose the sample fraction in tail index estimation. *J. Multivariate Anal.* 76, 226–248.
- de Punder, R., Diks, C., Laeven, R. & van Dijk, D. (2023, rev. 2025). Localizing strictly proper scoring rules. Tinbergen Institute DP 2023-084/III; JASA (2026), doi:10.1080/01621459.2025.2576189.
- Diks, C., Panchenko, V. & van Dijk, D. (2011). Likelihood-based scoring rules for comparing density forecasts in tails. *J. Econometrics* 163, 215–230.
- Fissler, T. & Ziegel, J. (2016). Higher order elicitability and Osband's principle. *Ann. Statist.* 44, 1680–1707.
- Gneiting, T. & Ranjan, R. (2011). Comparing density forecasts using threshold- and quantile-weighted scoring rules. *JBES* 29, 411–422.
- Gomes, M. I. & Oliveira, O. (2001). The bootstrap methodology in statistics of extremes: choice of the optimal sample fraction. *Extremes* 4, 331–358.
- Lerch, S., Thorarinsdottir, T., Ravazzolo, F. & Gneiting, T. (2017). Forecaster's dilemma: extreme events and forecast evaluation. *Statist. Sci.* 32, 106–127.
- Patton, A., Ziegel, J. & Chen, R. (2019). Dynamic semiparametric models for expected shortfall (and Value-at-Risk). *J. Econometrics* 211, 388–413.
- Politis, D. & Romano, J. (1994). Large sample confidence regions based on subsamples under minimal assumptions. *Ann. Statist.* 22, 2031–2050.
- Swanepoel, J. (1986). m out of n bootstrap for the maximum; cited via later reviews, not read directly.
- Taillardat, M. et al. (2019). Result that the weighted CRPS cannot detect tail non-equivalence; cited as Brehmer & Strokorb cite it, not read directly.
