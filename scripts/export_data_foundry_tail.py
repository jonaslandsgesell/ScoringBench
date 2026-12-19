"""Export built data-foundry containers to the parquet files the tail track's zero-inflated set reads.

Run it with a Python that has data-foundry installed, after `data-foundry dataset build` of each dataset:

    python scripts/export_data_foundry_tail.py --warehouse <data-foundry>/local-data-warehouse \
        --out data/tail_zero_inflated noaa_storm_events_damage frempl_french_motor_personal_line ...

Each file holds the container's feature columns and its target as ``target``. Weights, groups and the time
column are left out: the tail track draws its rows i.i.d. and is unweighted.
"""

from __future__ import annotations

import argparse
import uuid
from pathlib import Path

from data_foundry.curation_container import CuratedContainer, feature_columns


def newest_container(warehouse: Path, name: str) -> Path:
    """The newest container folder (named by its UUID) under ``<warehouse>/<name>``, next to the raw files."""
    folders = [p for p in (warehouse / name).iterdir() if p.is_dir() and _is_uuid(p.name)]
    if not folders:
        raise FileNotFoundError(f"no built container under {warehouse / name}")
    return max(folders, key=lambda p: p.stat().st_mtime)


def _is_uuid(s: str) -> bool:
    try:
        uuid.UUID(s)
    except ValueError:
        return False
    return True


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--warehouse", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("names", nargs="+")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.names:
        container = CuratedContainer.load(newest_container(args.warehouse, name))
        target = container.task_metadata.target_column_name
        frame = container.dataset[feature_columns(container)].copy()
        frame["target"] = container.dataset[target].astype(float).to_numpy()
        # The tail track's test set is a seeded permutation of the rows, so the row order must not depend on the
        # build: pricing_game_2017 comes out in a different order on each build, its sums differing in the last bit.
        frame["target"] = frame["target"].round(6)
        frame = frame.sort_values(list(frame.columns), kind="stable", na_position="last").reset_index(drop=True)
        frame.to_parquet(args.out / f"{name}.parquet", index=False)
        y = frame["target"]
        print(f"{name}: {len(frame)} rows, {frame.shape[1] - 1} features, target {target!r}, "
              f"zeros {(y == 0).mean():.1%}, q0.99 {y.quantile(0.99):.4g}, max {y.max():.4g}")


if __name__ == "__main__":
    main()
