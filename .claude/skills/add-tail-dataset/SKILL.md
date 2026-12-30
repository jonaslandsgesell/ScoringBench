---
name: add-tail-dataset
description: Add a regression dataset to the ScoringBench tail track (--track tailbench), or audit the ones it has. Checks first that the target has a heavy upper tail at the levels the track tests (positive mean row-wise index by a held-out bootstrap screen) and refuses the dataset otherwise; then checks size and target leaks, adds it to scoringbench/univariate/tail/config.py, and updates the SLURM array, README tables and a smoke run. Use whenever the user wants to add, propose, replace or re-check a tail-track dataset, or asks whether a dataset is heavy-tailed enough for the tail track.
argument-hint: <openml-id | parquet path> [target column]
user-invocable: true
---

# Add a dataset to the tail track

The tail track scores what a model predicts beyond what n training rows can show. That question only has an
answer on targets with a heavy upper tail. A dataset enters the track only when
`scripts/check_tail_index.py` says **HEAVY**. Do not relax the rule, the level or the interval to let a dataset
in; report the result to the user instead.

## Step 1: Gather inputs

Parse `$ARGUMENTS`. Ask only for what is missing.

| input | example | notes |
|---|---|---|
| source | OpenML id `42571`, or a parquet file | Data-foundry datasets are exported to `data/tail_zero_inflated/` (see `scripts/fetch_tail_zero_inflated.sh`) |
| name | `allstate_claims_severity` | snake_case; it is the results key in `output/.../raw/<model>/<name>.parquet` |
| target column | `target` | parquet only |
| leak columns | `["total_amount"]` | columns that contain the target or are measured after it |

## Step 2: Is the target a real tail?

Rule out targets with no tail before running anything:
- **Ranks, bins or classes.** A target binned into a few levels (Numerai: 5 levels in [0, 1]) has atoms and an
  upper endpoint, so it has no tail index.
- **Hard caps.** A target clipped at a maximum puts an atom at the top.
- **Signed targets** are fine; the check looks at the upper tail only.

## Step 3: Run the tail check

From the repository root:

```bash
PYTHONPATH=. .venv/bin/python .claude/skills/add-tail-dataset/scripts/check_tail_index.py --openml_id 42571
PYTHONPATH=. .venv/bin/python .claude/skills/add-tail-dataset/scripts/check_tail_index.py --parquet data/x.parquet --target_col target
PYTHONPATH=. .venv/bin/python .claude/skills/add-tail-dataset/scripts/check_tail_index.py --dataset_index      # audit every config entry
```

Use --drop for leaks on new inputs. Only HEAVY passes the exploratory screen. Require a positive
one-sided 95% lower bound from 199 pairs bootstrap draws. Refit all stages on each draw.
The screen fits a hurdle model when at least 1% of the original targets are exactly zero.
Keep the model type fixed in bootstrap draws. Report undefined draws. See the tail README.
An inconclusive result leaves the tail unresolved.

## Step 4: Size and leaks

- The screen needs at least 61,000 rows for separate boosting, regression and validation samples.
- The runner needs `len(y) >= N_TEST + CONTEXT_SIZE` (51 000 rows at the defaults; `tail/config.py`). The OpenML
  datasets have at least 160 000 rows, so that resamples barely overlap; say so if a new one has fewer.
- Read the column list. Drop every column that contains the target (sums, repeat measurements, totals) or ids and
  free text, in the entry's `drop` list.

## Step 5: Register it

Append the entry at the end of `DATASETS` in `scoringbench/univariate/tail/config.py`, so the
`--dataset_index` of every existing entry stays the same:

```python
DATASETS += [{"name": "<name>", "id": <openml id>, "drop": [<leak columns>]}]
# parquet: {"name": ..., "source": "parquet", "path": ..., "target_col": ..., "drop": [...]}
```

The launcher evaluates all registered datasets by default. Update the following files.
- `run_benchmark_tail.sbatch`: the dataset count and Slurm array bounds.
- `scoringbench/univariate/tail/README.md`: the run commands (`--array`, "all N tail datasets"), the Design table
  row for the dataset group, and the row of the "Dataset selection" table with the check's numbers.
- `scripts/fetch_tail_zero_inflated.sh`, if the indices of the zero-inflated datasets change.

## Step 6: Smoke run

Run it where the model requirements (`requirements_models.txt`) are installed, e.g. the cluster's `.venv`:

```bash
.venv/bin/python run_bench_regression.py --track tailbench --lite --models catboost_quantile \
    --dataset_index <index> --output_dir /tmp/tail_smoke
```

Check that it finishes without an `error` column, and that the right-tail columns are not NaN. They are NaN when
fewer than 20 test rows lie above `right_q99`. Then run the tail tests:

```bash
uv run --with pytest python -m pytest -q tests/univariate/test_tail_metrics.py tests/univariate/test_tail_synthetic.py
```

## Report

Tell the user the check's table row, the verdict, the leak columns you dropped, and the files you changed.
