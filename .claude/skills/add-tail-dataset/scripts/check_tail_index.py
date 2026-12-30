"""Estimate the average conditional tail index."""
import argparse

from scoringbench.univariate.tail import config
from scoringbench.univariate.tail.conditional import screen
from scoringbench.univariate.tail.runner import load_tail_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_index", type=int, nargs="*")
    parser.add_argument("--openml_id", type=int, nargs="*")
    parser.add_argument("--parquet")
    parser.add_argument("--target_col", default="target")
    parser.add_argument("--drop", nargs="*", default=[])
    args = parser.parse_args()
    datasets = []
    if args.dataset_index is not None:
        datasets.extend(config.DATASETS[i] for i in args.dataset_index or range(len(config.DATASETS)))
    for oid in args.openml_id or []:
        known = next((ds for ds in config.DATASETS if ds.get("id") == oid), None)
        drops = known["drop"] if known else []
        ds = dict(known) if known else {"name": f"openml_{oid}", "id": oid}
        ds["drop"] = sorted(set(drops + args.drop))
        datasets.append(ds)
    if args.parquet:
        datasets.append({"name": args.parquet, "source": "parquet", "path": args.parquet,
                         "target_col": args.target_col, "drop": args.drop})
    for ds in datasets:
        X, y = load_tail_dataset(ds)
        try:
            index = next((i for i, d in enumerate(config.DATASETS) if d["name"] == ds["name"]), 0)
            result = screen(X, y, index=index)
        except ValueError as exc:
            result = {"status": str(exc)}
        print(ds["name"], result, flush=True)


if __name__ == "__main__":
    main()
