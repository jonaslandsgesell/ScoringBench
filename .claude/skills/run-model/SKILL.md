---
name: run-model
description: Run a registered model through the full ScoringBench benchmark, preferably as a parallel SLURM array with one dataset per task, then check that every fold succeeded and rank it. Use after add-model, or whenever the user asks to run, benchmark, evaluate, rerun or resume a model on ScoringBench, locally or on a cluster. Hands over to submit-model for the pull requests.
argument-hint: <model_name>
user-invocable: true
---

# Run a model on ScoringBench

Input: a `model_name` key from `MODELS` in `scoringbench/univariate/models.py`. If it is missing
there, use the `add-model` skill first.

Prefer a SLURM cluster with one array task per dataset. Run on the local machine only if the user
has no cluster, or the model is cheap or calls a hosted API: see "Sequential mode" in step 4.

The ledger settings are fixed: seed 42, sample size 3000, 5 folds, 1 repeat. These are the defaults
of the runner, so do not pass other values. Never use `--lite` for ledger results: it uses 2 folds.

```bash
MODEL=<model_name>
OUT=output/output_univariate_scoringbench_d1_n3000
```

## 0. Ask about the environment

The skill does not know the user's machine or cluster. Use what the user or their personal
instructions already say, and ask them to tell you the rest before you submit anything:

- where to run: SLURM cluster, another machine, or local; and how to reach it (SSH host, login node),
- partitions, GPU types, time limit, quota, and spot or preemptible options,
- where the checkout and the Python environment are, and how to activate it (venv, conda, modules),
- where large files and caches may go, and whether compute nodes have internet access,
- which tokens the model needs (for example `HF_TOKEN`, `TABPFN_TOKEN`) and whether they are set
  there. Ask only if they are set. Never ask for the value or write it to a file in the repository.

Suggest that the user saves these facts in their personal `~/.claude/CLAUDE.md`. Do not write them
into this repository.

## 1. Prepare

1. Commit the wrapper on its branch, so the results belong to a known commit.
2. Get that commit onto the cluster (`git clone --recurse-submodules`, or `git fetch` and switch).
   The home directory must be shared with the compute nodes.
   Git LFS is required, and both submodules must be checked out and pulled, on the cluster and in
   the checkout that ranks the model:
   ```bash
   git lfs version && git lfs install
   git submodule update --init
   git submodule foreach 'git lfs pull'
   git submodule status         # a leading "-" means: not checked out
   head -c 4 "$OUT"/xgb_vector_quantile.parquet    # must print PAR1; "vers" means an LFS pointer
   ```
3. Create an environment there: `pip install -e ".[report]"` plus the model's line from
   `requirements_models.txt`. Activate it before `sbatch`; jobs inherit it.
4. Find a partition with `sinfo -s`. Take the smallest GPU that fits the model. Use a CPU partition
   for a CPU model. Prefer spot or preemptible nodes: finished folds are saved, so a requeued task
   continues where it stopped.
5. Set `--mem` to a value the node has: `scontrol show node <node>` prints `RealMemory` in MB. SLURM
   rejects a job that asks for more.

Never run the benchmark on a login node.

## 2. Warm the caches and count the datasets

Do this once, in a single job on a compute node, before the array:

```bash
srun <partition/gpu flags> --mem=<memory> --time=02:00:00 python -c "
from scoringbench.univariate.datasets import get_DATASETS_CONFIG, validate_datasets
print('N =', len(validate_datasets(get_DATASETS_CONFIG())))"
```

Every task loads and validates all datasets at startup. With a cold cache, all tasks download from
OpenML at once. A dataset whose download fails is kept in the list without validation, which can
shift the index of the datasets after it.

Confirm that `N` is the dataset count of the newest parquets in `$OUT`, and that no line says
`KEPT (validation error`. `N` was 98 when this skill was written. The array range is `0` to `N-1`.

## 3. Test one dataset

```bash
mkdir -p slurm_logs
sbatch --array=0 --partition=<partition> --gres=gpu:1 --mem=<memory> --time=02:00:00 --requeue \
    run_benchmark.sbatch --models "$MODEL" --output_dir "$OUT"
```

Always pass both arguments. Without `--models` the script runs every registered model. Without
`--output_dir` it writes to `./output_3000` instead of the ledger folder.

Set everything that depends on the cluster with `sbatch` flags, as above. They override the
`#SBATCH` lines in the script. For a CPU partition use `--gres=none`. If the cluster still needs an
edit of a `.sbatch` file, keep that edit local and **never commit it**.

Read the log in `slurm_logs/`. Check that the job used the GPU and that no fold printed
`FAILED with error`. Use its runtime and memory to set `--time` and `--mem` for the array.

## 4. Run the array

Tell the user the partition, the number of tasks, the concurrency limit and the estimated GPU hours.
Get their confirmation, then submit the same command with the full range:

```bash
sbatch --array=0-<N-1>%<max parallel> <flags from step 3> \
    run_benchmark.sbatch --models "$MODEL" --output_dir "$OUT"
```

- `%<max parallel>` limits how many tasks run at once. Respect the user's quota.
- Give each task its own GPU. `fit_time`, `predict_time` and `train_time` are ranked on the
  leaderboard, and a shared GPU distorts them.
- Use one GPU type for the whole run, for the same reason. Write down the type.
- Never let two tasks run the same dataset of the same model: they write the same file.

Monitor with `squeue --me` and `sacct -j <jobid> -X --format=JobID,State,Elapsed`.

### Sequential mode (no cluster)

Skip step 2 and the `sbatch` commands. Test one dataset, then run all datasets one after the other in
one process:

```bash
python run_bench_regression.py --models "$MODEL" --output_dir "$OUT" --dataset_index 0
python run_bench_regression.py --models "$MODEL" --output_dir "$OUT"
```

Estimate the total time from the first command and tell the user before you start the second one. Run
it in the background and write its output to a log file. If it stops, start the same command again:
it skips the finished folds. Then continue with step 5; `N` is the dataset count that the runner
prints as `FINAL CLEAN LIST`.

On a cluster, `sbatch` without `--array` also runs all datasets in one job. Use it only when an array
is not possible.

## 5. Check that the run is complete

A `COMPLETED` SLURM state is not proof. The runner catches a failed fold, stores an error row, and
exits with code 0. Check the raw files:

```bash
python - "$OUT/raw/$MODEL" <N> <<'PY'
import sys
from pathlib import Path
import pandas as pd

files = sorted(Path(sys.argv[1]).glob("*.parquet"))
df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
if "error" in df:
    failed = df[df["error"].notna()]
    print(failed[["dataset", "fold", "error"]].to_string() if len(failed) else "no failed folds")
    df = df[df["error"].isna()]
folds = df.groupby("dataset")["fold"].nunique()
print(f"{len(files)} of {sys.argv[2]} datasets, {len(df)} good folds")
print("incomplete:", folds[folds < 5].to_dict())
PY
```

The target is `N` datasets with 5 good folds each. Submit the array again for what is missing. The
runner skips good folds and runs error rows and missing folds again. If a fold fails again, fix the
cause in the wrapper.

If a fix changes the predictions, move `$OUT/raw/$MODEL` out of `$OUT/raw/` and run all datasets again. The runner
does not notice a code change, so a resumed run would mix results of two versions.

Do not submit an incomplete model. The ranking drops a dataset for **all** models when one ranked
model has no score on it.

## 6. Rank

This step is required. The results cannot be committed before `autorank_leaderboard.py` has run.

If the run was on a cluster, copy `$OUT/raw/$MODEL/` to the same path in the checkout that will
open the pull requests. Then run there:

```bash
git -C output lfs pull
python autorank_leaderboard.py --output_dir "$OUT"
python -I .claude/skills/review-submission/scripts/sanity.py "$OUT" "$MODEL"
git -C output status --short
```

`autorank_leaderboard.py` writes `$OUT/$MODEL.parquet` from the raw files and regenerates
`$OUT/figures/leaderboard/cd_data_*.json`. It aggregates every model under `$OUT/raw/`, so old raw
files of another model overwrite that model's published parquet. The status must show only the new
parquet and the JSON files. The `raw/` folders are ignored by git and are never committed.

## 7. Report

Give the user:
- coverage (datasets, folds, failures) and the warnings from `sanity.py`,
- the rank and mean rank for `crps`, `rmse`, `mae` and `interval_score_90`, from the JSON files,
- the wrapper commit, the GPU type, and the versions of the model package and torch,
- confirmation from `squeue --me` that no job is left.

Then offer the `submit-model` skill.

## Multivariate models

Use `run_benchmark_multivariate.sbatch` and the same steps, once per target dimension. Set
`OUT=output/output_multivariate_scoringbench_d<d>_n3000` and pass `--source scoringbench` and
`--target_dim <d>` after `--models` and `--output_dir`. In step 2, count with
`get_source("scoringbench").enumerate_datasets(<d>, 3000)` from `scoringbench.multivariate.sources`.
`sanity.py` is for univariate results only.
