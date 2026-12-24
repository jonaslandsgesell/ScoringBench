## Why this benchmark?
Proper scoring rules have long been used to rigorously evaluate probabilistic forecasts, but their application has been largely confined to classification tasks. ScoringBench is a Benchmark for **probabilistic regression** — an inherently continuous setting where models must predict full predictive distributions over real-valued targets.

This matters because modern tabular foundation models (e.g., TabPFN, TabICL) natively output full probability distributions, not just point estimates. This means that practically useful quantities such as **prediction intervals, quantile estimates, and uncertainty bounds are readily extracted from those base models** — but existing benchmarks have no way to measure how well those distributional outputs are calibrated or sharp.

ScoringBench was created to:
- Bring proper scoring rules (CRPS, CRLS, Interval Score, Beta-Energy Scores) to regression benchmarking, not just classification.
- Enable fair comparison of probabilistic regression models on the full predictive distribution.
- Highlight the value of distributional outputs for real-world decision making, where prediction intervals are often more actionable than point estimates.
- Support research and development of models that output full predictive distributions, not just point estimates.

For more details on the motivation and methodology, see the accompanying publications by the authors https://arxiv.org/abs/2603.29928 and https://arxiv.org/abs/2603.08206.

# ScoringBench

ScoringBench is a compact benchmarking suite for probabilistic regression on tabular data. It evaluates full predictive distributions using proper scoring rules (CRPS, CRLS, Interval Score, Beta-Energy, etc.). The codebase is lightweight and intended to be easy to run and extend.

## Quick overview — important scripts

- `run_bench_regression.py`: run the univariate benchmark (all datasets, models, CV folds). Use `--lite` for a fast smoke test and `--output_dir` to change the output path.
- `run_bench_regression_multivariate.py`: run the multivariate (d-dimensional target) benchmark. Defaults to writing `output_multivariate_d{d}_n{sample_size}/`. See the [Multivariate benchmark](#multivariate-benchmark-d-dimensional-targets) section.
- `autorank_leaderboard.py`: compute statistical rankings with critical-difference diagrams; generates JSON data and LaTeX tables in `<output_dir>/figures/leaderboard/`. Use `--output_dir` to choose the input/output folder (default `output_3000`). Works for both univariate and multivariate outputs.

## Related tools

- [autorank](https://sherbold.github.io/autorank/) — statistical ranking and critical-difference diagrams

## Benchmark output (summary)

Each run writes per-dataset per-model raw Parquet files to `output/raw/{model_name}/{dataset_name}.parquet`. This structure avoids concurrency issues when running multiple datasets in parallel (SLURM array jobs).

Typical directory structure:

- `<output_dir>/raw/{model_name}/{dataset_name}.parquet` — raw results organized by model and dataset
- `<output_dir>/{model_name}.parquet` — aggregated per-model parquet files (after running autorank_leaderboard.py)


## Workflow

1. `git clone --recurse-submodules https://github.com/jonaslandsgesell/ScoringBench.git` (needs `git lfs install`; in an existing clone run `git submodule update --init`; the multivariate datasets are the submodule `scoringbench/multivariate/multitarget_datasets`)
2. Add your custom wrapper with a unique name (see `scoringbench/univariate/wrappers/` and inherit `ProbabilisticWrapper`).
3. Run your model, writing into the ledger folder of the output repository (other models' results there are left untouched). Prefer a SLURM array, see [Parallel HPC Execution](#parallel-hpc-execution-slurm). Without a cluster, run [sequentially](#sequential-execution-no-cluster):
   `python run_bench_regression.py --models <model_name> --output_dir output/output_univariate_scoringbench_d1_n3000`
4. Rank. This must run before you commit any results; it writes the aggregated `<model_name>.parquet` and the JSON ranking files:
   `python autorank_leaderboard.py --output_dir output/output_univariate_scoringbench_d1_n3000`
5. Open two pull requests that link to each other:
   - **Results**, to [ScoringBenchOutput](https://github.com/jonaslandsgesell/ScoringBenchOutput) (the `output` submodule): your aggregated `<model_name>.parquet` and the regenerated `figures/leaderboard/cd_data_*.json`, both through git LFS. Never commit the `raw/` folders; they are in `.gitignore`. This serves as a public ledger and allows traceability.
   - **Wrapper**, to [ScoringBench](https://github.com/jonaslandsgesell/ScoringBench): the wrapper, its registration, dependency and tests. **Do not commit the changed `output` submodule pointer**, and do not commit `.sbatch` files that you changed for your own cluster.
   If a remote changed in the meantime, prefer `git pull --rebase` to a merge. In the output repository, do not merge the ranking JSON files: take the remote state, add your `<model_name>.parquet` again and rerun `autorank_leaderboard.py`.
6. The maintainers review and merge both pull requests, and then bump the `output` submodule. This keeps the code separate from the results.
7. https://scoringbench.com will then automatically display the updated leaderboard; the data is also available in the repository.

With [Claude Code](https://claude.com/claude-code), the skills `add-model`, `run-model` and `submit-model` in `.claude/skills/` guide you through these steps.

## Multivariate benchmark (d-dimensional targets)

The multivariate benchmark evaluates **purely sample-based** models on
`d`-dimensional targets using proper scoring rules that are estimated directly
from draws (energy score, variogram score, Dawid-Sebastiani). Everything lives
under `scoringbench/multivariate/`; edit `scoringbench/multivariate/models.py`
(`MODELS`) to add / swap models.

```bash
# 5-fold CV, all datasets, defaults (d=3, sample_size=3000, source=scoringbench)
python run_bench_regression_multivariate.py

# Statistical rankings + critical-difference diagrams
python autorank_leaderboard.py --output_dir output_multivariate_scoringbench_d3_n3000
```

See [`scoringbench/multivariate/README.md`](scoringbench/multivariate/README.md)
for the full documentation: dataset sources (`--source`), the synthetic
randomized R-vine generator for synthetic data and its reproducibility guarantees, output
directory layout, and how to analyze results.

## Tests

Run the test suite with:

```
python -m pytest tests
```

## Examples & Diagnostics

### Configuration Comparison Diagnostic

Diagnostic script to evaluate how hyperparameters affect distributional metrics:

```python
import numpy as np
import pandas as pd
import time
from scoringbench.univariate.wrappers.tabpfn import TabPFNWrapper
from scoringbench.univariate.metrics import compute_metrics

CONFIGS = [
    {"name": "v2.5: param=0.9", "model_path": "tabpfn-v2.5-regressor-v2.5_real.ckpt", "hyperparameter": 0.9},
    {"name": "v2.5: param=1.0", "model_path": "tabpfn-v2.5-regressor-v2.5_real.ckpt", "hyperparameter": 1.0},
    {"name": "v2.6: param=0.9", "model_path": "tabpfn-v2.6-regressor-v2.6_default.ckpt", "hyperparameter": 0.9},
    {"name": "v2.6: param=1.0", "model_path": "tabpfn-v2.6-regressor-v2.6_default.ckpt", "hyperparameter": 1.0},
]

def evaluate_config(X_train, y_train, X_test, y_test, config_dict):
    model = TabPFNWrapper(n_estimators=8, random_state=42, **{k: v for k, v in config_dict.items() if k != "name"})
    t0 = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - t0
    
    y_test_np = np.asarray(y_test, dtype=float)
    dist = model.predict_distribution(X_test)
    metrics = compute_metrics(dist, y_test_np)
    metrics["train_time"] = train_time
    return metrics

# Generate data & evaluate
rng = np.random.default_rng(42)
n_train, n_test, n_features = 100, 200, 2
X = rng.normal(0, 1, (n_train + n_test, n_features))
y = X @ rng.normal(0, 1, n_features) + rng.normal(0, 1, n_train + n_test)

results = [{"config_name": cfg["name"], **evaluate_config(X[:n_train], y[:n_train], X[n_train:], y[n_train:], cfg)} 
           for cfg in CONFIGS]
df = pd.DataFrame(results)
print(df)
```

**Metrics evaluated:** CRPS, log-score, CRLS, sharpness, dispersion, interval scores, beta-energy scores, quantile weighted WCRPS (left, center, right), and others.

### CI/CD Assertions

Add regression tests to your pipeline using ScoringBench metrics:

```python
import numpy as np
from scoringbench.univariate.wrappers.tabpfn import TabPFNWrapper
from scoringbench.univariate.metrics import compute_metrics

model = TabPFNWrapper(n_estimators=8, random_state=42, model_path="tabpfn-v2.6-regressor-v2.6_default.ckpt")
model.fit(X_train, y_train)

y_test_np = np.asarray(y_test, dtype=float)
dist = model.predict_distribution(X_test)
metrics = compute_metrics(dist, y_test_np)

# Assert on distributional metrics
assert metrics["crps"] < 0.5, f"CRPS {metrics['crps']} exceeds threshold"
assert metrics["log_score"] < 1.0, f"log_score {metrics['log_score']} exceeds threshold"
assert not np.any(np.isnan(dist.mean())), "Predictions contain NaN"
assert not np.any(np.isinf(dist.mean())), "Predictions contain Inf"
```

### Parallel HPC Execution (SLURM)

Run the benchmark in parallel, one dataset per array task (98 datasets, indices 0–97):

```bash
# One model, results into the ledger folder:
sbatch --array=0-97 run_benchmark.sbatch --models <model_name> \
    --output_dir output/output_univariate_scoringbench_d1_n3000

# Single dataset:
sbatch --array=42 run_benchmark.sbatch --models <model_name> \
    --output_dir output/output_univariate_scoringbench_d1_n3000

# All models, results into ./output_3000:
sbatch --array=0-97 run_benchmark.sbatch

# Sequential mode, all datasets in one job:
sbatch run_benchmark.sbatch --models <model_name> \
    --output_dir output/output_univariate_scoringbench_d1_n3000
```

Arguments after the script name go to `run_bench_regression.py`. Set the partition, GPU, memory and time of your cluster with `sbatch` flags before the script name, for example `--partition=<p> --gres=gpu:1 --mem=<m>`. They override the `#SBATCH` lines, so the file needs no edit.

### Sequential execution (no cluster)

Run all datasets one after the other on your own machine:

```bash
python run_bench_regression.py --models <model_name> \
    --output_dir output/output_univariate_scoringbench_d1_n3000
```

If the run stops, start the same command again. It skips the finished folds.
