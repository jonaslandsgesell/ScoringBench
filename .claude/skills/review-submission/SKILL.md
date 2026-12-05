---
name: review-submission
description: Review an external model submission to ScoringBench that arrives as a pull request (a wrapper PR on ScoringBench plus a companion results PR on ScoringBenchOutput). Use whenever the user asks to check, review, verify or "see if I can merge" a submission / new-model PR, or asks whether submitted benchmark numbers are honest or reproducible. Discovers both PRs, checks them out under /tmp, sanity-checks the results parquet, regenerates the autorank leaderboards and compares them byte for byte, and reruns the model on 4-5 random datasets to confirm the raw per-fold scores reproduce within 1%. Ends with a merge verdict.
argument-hint: "[<ScoringBench PR number>]"
user-invocable: true
---

# Review a model submission PR

A submission is two pull requests:

- **Wrapper PR** on `jonaslandsgesell/ScoringBench`: a new `scoringbench/univariate/wrappers/<x>.py`,
  registration in `wrappers/__init__.py`, `models.py`, `models.json`, `requirements_models.txt`, tests.
- **Results PR** on `jonaslandsgesell/ScoringBenchOutput` (the `output` submodule): a new
  `output_univariate_scoringbench_d1_n3000/<model>.parquet` (Git LFS) and regenerated
  `figures/leaderboard/cd_data_*.json`.

The goal is a verdict: **can the user merge?** The main question is whether the numbers are
honest, i.e. whether the submitted parquet is what the submitted wrapper actually produces.

Helper scripts live next to this file in `scripts/`. Run them with `python -I` so nothing from
the untrusted checkout is imported by accident, except where the checkout is installed on purpose.

## 1. Discover the PRs

```bash
gh pr list -R jonaslandsgesell/ScoringBench --state open
gh pr list -R jonaslandsgesell/ScoringBenchOutput --state open
gh pr view <N> -R jonaslandsgesell/ScoringBench --json title,body,author,files,commits,headRefOid
gh pr diff <N> -R jonaslandsgesell/ScoringBench
```

The wrapper PR body normally links its companion results PR; if not, match by model key or author.
Note the model key (e.g. `tabsil_v1_5`), the claimed hardware and package versions, the claimed
dataset/fold coverage and the rank table in the description: these are all things to verify.

Read the wrapper diff. Check that it:
- loads pinned weights / a pinned package version (so the run is reproducible),
- builds the distribution from the model's own output (no tuning on test data, no use of `y_test`),
- passes `train_range` and sets `supports_categorical` correctly,
- if it passes an external `mean=` to `from_histogram`, note that RMSE then uses that mean while
  MAE uses the histogram median (see step 3).

## 2. Temporary checkouts under /tmp

```bash
W=/tmp/review_<model>; mkdir -p $W && cd $W
git clone -q --reference <local ScoringBench> <local ScoringBench> sb
cd sb && git remote set-url origin git@github.com:jonaslandsgesell/ScoringBench.git \
  && git fetch -q origin pull/<N>/head:pr master && git checkout -q pr
git merge-base --is-ancestor origin/master pr && echo "up to date with master"

cd $W && GIT_LFS_SKIP_SMUDGE=1 git clone -q --reference <local ScoringBench>/output \
  git@github.com:jonaslandsgesell/ScoringBenchOutput.git out
cd out && git fetch -q origin pull/<M>/head:pr && git checkout -q pr
git lfs pull --include="output_univariate_scoringbench_d1_n3000/*.parquet"
head -c 4 output_univariate_scoringbench_d1_n3000/<model>.parquet   # must print PAR1, not an LFS pointer
```

Check the results PR touches only the new parquet plus the leaderboard JSONs (`gh pr view --json files`);
other models' parquets must be unchanged.

## 3. Sanity-check the parquet

```bash
<project python> -I .claude/skills/review-submission/scripts/sanity.py \
    $W/out/output_univariate_scoringbench_d1_n3000 <model>
```

It reports, and you should look at:
- **Schema** equal to the other models' parquets (old ones may also have `error`/`error_type`).
- **Coverage**: every dataset the other models have, 5 folds each.
- **NaN/inf**: NaN is only expected in the density-based columns (`cde_loss`, `dpd_*`,
  `pseudospherical_*`, `pit_ks_*`) on discrete-target folds, and that pattern must match a recent
  model's parquet. `discrete_y` may disagree with *old* parquets (the flag logic changed); compare
  against the most recently added models.
- **Identities**: `crps == crts_alpha_2.0 == energy_score_beta_1.0`.
- **MAE vs RMSE**: MAE uses the distribution's *median* and RMSE the *mean*, so `mae > rmse` on a
  fold means the predictive distribution and the point prediction disagree. That is a model defect
  rather than fraud, but list the datasets: they make good reproduction targets.
- **Plausibility vs the field**: mean rank, wins, ratio to the best/median model, head-to-head with
  the strongest TFMs. **Too good to be true** (e.g. >5% better than the best existing model on many
  datasets, near-perfect coverage everywhere) is a red flag. Report the worst outliers too.

## 4. Regenerate the autorank leaderboards

Run the PR's `autorank_leaderboard.py` on a copy of the PR's output dir and compare every JSON:

```bash
mkdir -p $W/lb && cp -R $W/out/output_univariate_scoringbench_d1_n3000 $W/lb/
(cd $W/sb && <project python> autorank_leaderboard.py --output_dir $W/lb/output_univariate_scoringbench_d1_n3000 > $W/lb.log 2>&1)
for f in $W/out/output_univariate_scoringbench_d1_n3000/figures/leaderboard/cd_data_*.json; do
  cmp -s "$f" "$W/lb/output_univariate_scoringbench_d1_n3000/figures/leaderboard/$(basename $f)" || echo "DIFF $(basename $f)"
done
```

Expect 0 differences. Small float differences can come from different autorank/scipy/numpy
versions; if so, check whether the ranks still agree before calling it a failure. Then check the
rank table in the PR description against the JSONs (`rank`, `meanrank` of the model entry in
`cd_data_<metric>.json`).

## 5. Reproduce raw scores on 4-5 random datasets (the honesty check)

1. **Environment**: an isolated venv under `$W`, installing the PR checkout plus the exact versions
   the PR states. If the model package conflicts with scoringbench's pins (e.g. numpy), use an
   override file as the submitter did, and report the conflict.
   ```bash
   cd $W && uv venv -q -p 3.12 venv && source venv/bin/activate
   uv pip install -q [--override ovr.txt] -e ./sb '<pkg>==<ver>' <pinned deps from the PR>
   ```
2. **Pick datasets**: 4-5 datasets chosen **at random** from the parquet's dataset list, so the
   submitter cannot predict them. If the datasets the submitter says they reproduced are among them,
   that's fine, but include at least 2 they did not mention, and add 1-2 from the anomaly list of
   step 3 if there was one. On a CPU-only machine, avoid huge-feature datasets if the random draw
   allows; rows are capped at 3000 anyway. Say which were drawn and why.
   ```bash
   <project python> -I .claude/skills/review-submission/scripts/pick_datasets.py \
       $W/out/output_univariate_scoringbench_d1_n3000/<model>.parquet 5
   ```
3. **Run** with the benchmark settings (seed 42, sample_size 3000, 5 folds, 1 repeat), in the
   background (it can take tens of minutes on CPU); watch the log for `Dataset:`/`Traceback`:
   ```bash
   $W/venv/bin/python -I .claude/skills/review-submission/scripts/repro.py \
       <model> <ds1,ds2,...> $W/repro_out > $W/repro.log 2>&1
   ```
4. **Compare** per fold against the submitted parquet:
   ```bash
   <project python> -I .claude/skills/review-submission/scripts/compare.py \
       $W/out/output_univariate_scoringbench_d1_n3000/<model>.parquet $W/repro_out/raw/<model> --tol 0.01
   ```
   For each dataset it prints a markdown table of the **rerun vs reported scores with the % error**:
   `metric | rerun | reported | % error | max fold % err | status`. Values are fold means; "% error"
   compares the means and "max fold % err" is the worst single fold, which is what gets graded.
   Coverages are shown in percentage points. By default it lists the key metrics (crps, rmse, mae,
   interval_score_90, r2, coverage_90, crts_alpha_1.01, wcrps_left/right, energy_score_beta_0.5,
   cde_loss) plus every metric that fails; `--all` lists every metric. It ends with a summary table
   across datasets.
   The criterion is **max relative error < 1% on the raw per-fold scores** (crps, rmse, mae,
   interval scores, crts, wcrps, energy scores, r2; coverages compared as absolute difference < 0.01).
   Timing columns and `pit_ks_pvalue` are excluded. The script also prints a separate "headline"
   column (crps, rmse, mae, interval_score_90): tail-weighted scores such as `crts_alpha_1.01`
   and `wcrps_*` amplify tiny numerical differences, so a run can be within 1% on the headline
   metrics and still miss on them. Report both; a PASS needs all core metrics within 1%.
   For reference, the TabSil 1.5 review (PR #21, H100 submission, CPU rerun) gave: Moneyball PASS
   (0.09%); boston headline 0.23% but crts_alpha_1.01 2.8%; cpu_act / 227_cpu_small ~5% on crps
   and ~9% on wcrps_right with rmse within 0.3%, i.e. an unstable predictive distribution plus
   CPU-vs-GPU noise, not fabricated numbers. A CPU rerun of a GPU submission will often miss the
   strict bar; rerun on a GPU before failing a submission on that alone.

**Interpreting a miss**: identical code on different hardware (CPU vs GPU, different GPU, different
torch) is not bit-identical. If a dataset misses 1% *and* your hardware differs from the submitter's:
- check whether the differences have both signs and the means agree (random noise) or are all one way
  in the submitter's favour (suspicious),
- check whether the point metrics (rmse) agree tightly while the distributional ones drift; that
  points to a numerically unstable predictive distribution (e.g. the datasets flagged in step 3),
- if possible rerun that dataset on hardware matching the submitter's (a GPU) before concluding.
State plainly which datasets passed and which did not and why. Never round a miss into a pass.

## 6. Verdict

Report, concisely:
- **Verdict**: merge / merge with caveats / don't merge yet, and why.
- **Reproduction tables, always shown in the reply** (copy them from `compare.py`'s output):
  - one table per rerun dataset with the scores from the rerun and the reported scores side by
    side, with the % error: `metric | rerun | reported | % error | max fold % err | status`, at
    least for crps, rmse, mae, interval_score_90, coverage_90 and any failing metric;
  - the summary table: dataset | headline max % | all scores max % | worst metric | PASS/FAIL;
  - the hardware of the rerun vs the submitter's (e.g. CPU vs H100), since it explains small errors.
- Autorank: N/51 JSONs identical; the description's ranks match or not.
- Sanity findings and plausibility (where the model lands, anything too good or broken).
- Caveats for the user or to raise with the submitter (dependency conflicts, model defects).
- Merge order: wrapper PR on ScoringBench first, then the results PR, then bump the `output`
  submodule on ScoringBench master.
- Where the temporary checkout is (`$W`) so the user can delete it.

Do not merge, approve or comment on the PRs yourself unless the user asks.
