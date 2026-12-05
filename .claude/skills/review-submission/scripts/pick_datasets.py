"""Pick k random datasets from a submitted parquet (unseeded on purpose).

usage: python -I pick_datasets.py <model parquet> [k=5]
"""
import random
import sys

import pandas as pd

ds = sorted(pd.read_parquet(sys.argv[1]).dataset.unique())
k = int(sys.argv[2]) if len(sys.argv) > 2 else 5
print(",".join(random.SystemRandom().sample(ds, k)))
