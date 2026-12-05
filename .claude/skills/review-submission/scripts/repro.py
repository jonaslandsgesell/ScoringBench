"""Rerun one model on a few datasets with the benchmark settings.

usage: python -I repro.py <model key> <ds1,ds2,...> <out dir>
Run with the review venv's python (which has the PR checkout installed).
"""
import sys
import time
from pathlib import Path

from scoringbench.univariate.datasets import get_DATASETS_CONFIG
from scoringbench.univariate.models import MODELS
from scoringbench.univariate.runner import run_benchmark

model, names, out = sys.argv[1], sys.argv[2].split(","), Path(sys.argv[3])
cfgs = [c for c in get_DATASETS_CONFIG() if c.get("name") in names]
missing = set(names) - {c["name"] for c in cfgs}
if missing:
    sys.exit(f"unknown datasets: {sorted(missing)}")
print("datasets:", [c["name"] for c in cfgs], flush=True)
t0 = time.time()
run_benchmark(cfgs, {model: MODELS[model]}, out, seed=42, sample_size=3000, n_repeats_cv=1)
print("done", round(time.time() - t0), "s")
