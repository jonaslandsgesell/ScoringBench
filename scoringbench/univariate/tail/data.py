"""Load the same target and covariates for evaluation and screening."""

import numpy as np
import pandas as pd

from ..datasets import load_dataset


def load_tail_dataset(ds: dict) -> tuple[pd.DataFrame, pd.Series]:
    X, y = load_dataset({k: v for k, v in ds.items() if k != "drop"})
    X = X.drop(columns=ds["drop"])
    ok = np.isfinite(y.to_numpy(dtype=float))
    return X[ok].reset_index(drop=True), y[ok].reset_index(drop=True)
