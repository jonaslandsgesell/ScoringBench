#!/bin/bash
# Tail track: one SLURM array task per tail dataset (registered IDs from 5 onward need
# scripts/fetch_tail_zero_inflated.sh first).
#
#   sbatch run_benchmark_tail.sbatch                        # context size 1000
#   CONTEXT_SIZE=500 sbatch run_benchmark_tail.sbatch
#   MODELS="causilo_v1_5 kumo_tabular_large" sbatch run_benchmark_tail.sbatch  # add models to a run
#
# Then rank:  python autorank_leaderboard.py --output_dir output/output_tail_redraw_univariate_d1_n1000
#
# tabpfn_v4_api needs TABPFN_TOKEN; without it the token in ~/.cache/tabpfn/auth_token is used.
#SBATCH --array=1,3,4,5,6,7,9,10
#SBATCH --partition=gpurtxpro6000flex
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --job-name=sb-tail
#SBATCH --output=slurm_logs/%x-%A_%a.out
#SBATCH --error=slurm_logs/%x-%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
PY="${PY:-.venv/bin/python}"
CONTEXT_SIZE="${CONTEXT_SIZE:-1000}"
if [ -z "${TABPFN_TOKEN:-}" ] && [ -f ~/.cache/tabpfn/auth_token ]; then
    TABPFN_TOKEN="$(cat ~/.cache/tabpfn/auth_token)"
    export TABPFN_TOKEN
fi

"${PY}" run_bench_regression.py --track tailbench \
    --dataset_index "${SLURM_ARRAY_TASK_ID}" \
    --context_size "${CONTEXT_SIZE}" \
    ${MODELS:+--models ${MODELS}} \
    --output_dir "output/output_tail_redraw_univariate_d1_n${CONTEXT_SIZE}"
