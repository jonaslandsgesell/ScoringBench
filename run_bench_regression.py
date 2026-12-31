#module load Python/3.11.1-GCCcore-10.3.0
#srun --partition=gpu --gres=gpu:RTX-AN_EPOCHS0:1 --pty bash
"""
run_bench_regression.py — ScoringBench front script.

The benchmark line-up lives in ``scoringbench/univariate/models.py`` — edit the
``MODELS`` dict there to add models.  Everything else is automatic.

Usage
-----
    python run_bench_regression.py           # 5-fold CV, all datasets
    python run_bench_regression.py --lite    # 2-fold CV (fast smoke test)
    python run_bench_regression.py --output_dir my_results/
    python run_bench_regression.py --seed 0 --sample_size 1000
    python run_bench_regression.py --models my_model_v1   # only these MODELS keys

Tail track (small training sets, a fresh test set per split, tail scoring rules):
    python run_bench_regression.py --track tailbench --context_size 1000
    python run_bench_regression.py --track tailbench --lite   # 2 resamples, 5000 test rows
"""

import sys
from pathlib import Path

#os.environ['HF_TOKEN'] = 'hf_hash'  # set your Hugging Face token here for tabpfn, or have it in your environment variables for automatic pick-up by the wrapper

project_root = Path(__file__).resolve().parent
sys.path.insert(0, str(project_root))

import argparse

from scoringbench.univariate import config as cfg
from scoringbench.univariate.datasets import get_DATASETS_CONFIG, validate_datasets
from scoringbench.univariate.runner import run_benchmark
from scoringbench.univariate.utils import set_seed

# 👉 To add / remove / swap models, edit the MODELS dict in:
#        scoringbench/univariate/models.py
from scoringbench.univariate.models import MODELS
from scoringbench.univariate.tail import config as tail_cfg


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="ScoringBench regression benchmark")
    p.add_argument(
        "--track", choices=["scoringbench", "tailbench"], default="scoringbench",
        help="scoringbench: K-fold CV on subsamples, all scoring rules. tailbench: "
             "small training contexts, a fresh test set per split, tail scoring rules "
             "(see scoringbench/univariate/tail/).",
    )
    p.add_argument("--context_size", type=int, default=tail_cfg.CONTEXT_SIZE,
                   help="tailbench: training rows per resample")
    p.add_argument("--n_resamples", type=int, default=tail_cfg.N_RESAMPLES,
                   help="tailbench: train/test splits per dataset (stored as fold)")
    p.add_argument("--n_test", type=int, default=tail_cfg.N_TEST,
                   help="tailbench: test rows per split")
    p.add_argument(
        "--lite", action="store_true",
        help="2-fold CV — quick smoke test over all datasets",
    )
    p.add_argument(
        "--output_dir", default=None,
        help="Directory for results (default: ./output/ with per-model subfolders)",
    )
    p.add_argument("--seed",          type=int, default=cfg.SEED)
    p.add_argument("--sample_size",   type=int, default=cfg.SAMPLE_SIZE)
    p.add_argument("--n_repeats_cv",  type=int, default=cfg.N_REPEATS_CV,
                   help="Number of repeated CV rounds (each uses a fresh resample)")
    p.add_argument(
        "--models", nargs="+", default=None,
        help="Keys of MODELS to run (default: all; tailbench: tail/config.py MODELS). "
             "Results of other models in --output_dir are left untouched.",
    )
    p.add_argument(
        "--dataset_index", type=int, default=None,
        help="0-based index into DATASETS_CONFIG. If set, only that one dataset "
             "is benchmarked (for SLURM array jobs). If omitted, all datasets run.",
    )
    return p.parse_args()


def run_tail_track(args):
    from scoringbench.univariate.tail.runner import run_tail_benchmark

    names = args.models if args.models is not None else tail_cfg.MODELS
    unknown = [m for m in names if m not in MODELS]
    if unknown:
        print(f"Error: unknown --models {unknown}; available: {sorted(MODELS)}")
        sys.exit(1)
    indices = tail_cfg.BENCHMARK_INDICES
    if args.dataset_index is not None:
        if args.dataset_index not in indices:
            raise ValueError(f"Tail benchmark dataset IDs are {indices}. Use the standalone screen for candidates.")
        indices = (args.dataset_index,)
    datasets = [tail_cfg.DATASETS[i] for i in indices]
    n_resamples, n_test = (2, 5_000) if args.lite else (args.n_resamples, args.n_test)
    output_dir = (Path(args.output_dir) if args.output_dir else
                  project_root / "output" / f"output_tail_redraw_univariate_d1_n{args.context_size}")
    run_tail_benchmark(datasets, {m: MODELS[m] for m in names}, output_dir,
                       context_size=args.context_size, n_resamples=n_resamples, n_test=n_test, seed=args.seed)


if __name__ == "__main__":
    args = parse_args()
    set_seed(args.seed)

    if args.track == "tailbench":
        run_tail_track(args)
        sys.exit(0)

    if args.models is not None:
        unknown = [m for m in args.models if m not in MODELS]
        if unknown:
            print(f"Error: unknown --models {unknown}; available: {sorted(MODELS)}")
            sys.exit(1)
        model_factories = {m: MODELS[m] for m in args.models}
    else:
        model_factories = MODELS

    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        # Use a single shared output directory that contains per-model subfolders
        output_dir = project_root / "output"
    n_folds = 2 if args.lite else cfg.N_FOLDS
    n_folds = 2 if args.lite else cfg.N_FOLDS

    if output_dir.exists():
        print(f"Resuming into existing output directory: {output_dir}")
        print("Completed (dataset, fold) pairs will be skipped.")

    # === LAZY LOAD & VALIDATE DATASETS ONLY WHEN BENCHMARK RUNS ===
    print("Loading and validating datasets...")
    all_datasets = get_DATASETS_CONFIG()
    validated_datasets = validate_datasets(all_datasets)
    
    if args.dataset_index is not None:
        if args.dataset_index < 0 or args.dataset_index >= len(validated_datasets):
            print(f"Error: --dataset_index {args.dataset_index} is out of range "
                  f"(0..{len(validated_datasets) - 1} for {len(validated_datasets)} datasets).")
            sys.exit(1)
        datasets_to_run = [validated_datasets[args.dataset_index]]
        print(f"Running single dataset #{args.dataset_index}: "
              f"{datasets_to_run[0]['name']}")
    else:
        datasets_to_run = validated_datasets

    run_benchmark(
        datasets_config=datasets_to_run,
        model_factories=model_factories,
        output_dir=output_dir,
        n_folds=n_folds,
        n_repeats_cv=args.n_repeats_cv,
        seed=args.seed,
        sample_size=args.sample_size,
    )
