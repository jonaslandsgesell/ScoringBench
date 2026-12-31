"""Screen the tail datasets and write the estimates and LaTeX for Table 1."""

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from . import conditional, config
from .data import load_tail_dataset

SOURCES = {
    "bemtpl97": "Belgian MTPL",
    "noaa_storm_events_damage": "NOAA NCEI",
    "frempl_french_motor_personal_line": "CASdatasets",
    "pricing_game_2017_french_mtpl": "CASdatasets",
    "pricing_game_2016_french_fleet": "freakonometrics",
    "australian_vehicle_insurance_2004_2005": "CRAN insuranceData",
}


def table(data):
    """Render the complete table without an existing paper or template."""
    pct = 100 * config.HURDLE_MIN_SHARE
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Conditional tail index estimates at the three fixed levels in "
        r"\eqref{eq:mean-conditional-index}. $N$ counts all rows. The last column reports "
        r"nominal two-sided $90\%$ percentile intervals from 199 full refits. "
        r"Bold estimates pass the screen (unrounded lower endpoint above $0.05$). "
        rf"Datasets marked $^{{*}}$ have at least ${pct:g}\%$ zeros in training and use the hurdle quantiles in "
        r"\cref{app:hurdle}.}",
        r"\label{tab:datasets}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llrrrr@{}}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Source} & $N$ & Zeros & $\widehat{\xi}$ & $90\%$ CI \\",
    ]
    previous = None
    for row in data.itertuples():
        if row.group != previous:
            lines.append(r"\midrule" if previous is None else r"\addlinespace")
            lines.append(r"\multicolumn{6}{@{}l}{\textit{" + row.group + "}} " + r"\\")
            previous = row.group
        escaped = "".join("\\" + ch if ch in "_%#&{}$" else ch for ch in row.dataset)
        name = r"\texttt{" + escaped + "}"
        if row.hurdle:
            name += "$^{*}$"
        interval = "---"
        if np.isfinite([row.lower, row.upper]).all():
            interval = f"$[{row.lower:.3f}, {row.upper:.3f}]$"
        estimate = f"${row.xi:.3f}$" if np.isfinite(row.xi) else "---"
        if row.status == "HEAVY":
            estimate = rf"$\mathbf{{{row.xi:.3f}}}$"
        fields = [name, row.source, f"{row.n:,}", rf"{row.zero_share * 100:.3f}\%", estimate, interval]
        lines.append(" & ".join(fields) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def write_draws(path, index, name, X, y, draws):
    with path.open("w", newline="") as stream:
        for i, fit in enumerate(conditional.refits(X, y, index=index, draws=draws)):
            if i == 0:
                writer = csv.DictWriter(stream, fieldnames=["dataset", *fit])
                writer.writeheader()
            writer.writerow({"dataset": name, **fit})
            stream.flush()


def collect(directory, index, name, y):
    files = sorted(directory.glob(f"{index}_*.csv"))
    if not files:
        raise FileNotFoundError(f"No refits for {name} in {directory}")
    sample = pd.concat(pd.read_csv(f) for f in files)
    if not sample.dataset.eq(name).all():
        raise ValueError(f"Dataset mismatch in refits for {name}")
    return conditional.summarize(sample, y)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--dataset_index", nargs="+", type=int, choices=range(len(config.DATASETS)))
    select.add_argument("--openml_id", type=int)
    select.add_argument("--parquet", type=Path)
    parser.add_argument("--target_col", default="target")
    parser.add_argument("--drop", nargs="*", default=[])
    parser.add_argument("--output_dir", type=Path, default=Path("output/tail_screen"))
    parser.add_argument(
        "--refit_dir", type=Path, help="Root of the refits and mixture_refits directories"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--summarize", action="store_true", help="Read completed draws without refitting")
    mode.add_argument(
        "--draw_range",
        nargs=2,
        type=int,
        metavar=("START", "STOP"),
        help="Write only these draws, with STOP exclusive",
    )
    args = parser.parse_args()
    start, stop = args.draw_range or (0, 200)
    if not 0 <= start < stop <= 200:
        parser.error("Expected 0 <= START < STOP <= 200")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    selected = [(i, config.DATASETS[i]) for i in args.dataset_index or range(len(config.DATASETS))]
    if args.openml_id is not None:
        known = [(i, ds) for i, ds in selected if ds.get("id") == args.openml_id]
        selected = known or [(0, dict(name=f"openml_{args.openml_id}", id=args.openml_id, drop=[]))]
    if args.parquet:
        selected = [
            (
                0,
                dict(
                    name=args.parquet.stem,
                    path=str(args.parquet),
                    source="parquet",
                    target_col=args.target_col,
                    drop=[],
                ),
            )
        ]
    for index, ds in selected:
        ds = dict(ds, drop=sorted(set(ds["drop"] + args.drop)))
        X, y = load_tail_dataset(ds)
        name = ds["name"]
        train, _, _ = conditional.split_rows(len(y))
        folder = "mixture_refits" if conditional.uses_hurdle(y.to_numpy()[train]) else "refits"
        directory = (args.refit_dir or args.output_dir) / folder
        if not args.summarize:
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"{index}_{start}.csv"
            if path.exists():
                parser.error(f"{path} exists. Use --summarize or choose a fresh --output_dir.")
            write_draws(path, index, name, X, y, range(start, stop))
        if args.draw_range:
            continue
        result = collect(directory, index, name, y)
        if "id" in ds:
            source, group = str(ds["id"]), "OpenML"
        elif name in SOURCES and not args.parquet:
            source, group = SOURCES[name], "Zero-inflated, TabArena v0.2"
        else:
            source, group = "Parquet", "Other datasets"
        records.append(dict(dataset=name, source=source, group=group, **result))
        print(name, result, flush=True)
    if records:
        data = pd.DataFrame(records)
        data.to_csv(args.output_dir / "refit_intervals.csv", index=False)
        (args.output_dir / "dataset_table.tex").write_text(table(data))


if __name__ == "__main__":
    main()
