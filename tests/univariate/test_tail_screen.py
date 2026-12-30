"""Integration checks for the optional dataset audit."""

import numpy as np
import pandas as pd
import pytest

from scoringbench.univariate.tail import screen


def test_standalone_table(tmp_path, monkeypatch):
    y = pd.Series([0.0] + [1.0] * 99)
    monkeypatch.setattr(screen, "load_tail_dataset", lambda ds: (None, y))

    def refits(X, target, *, index, draws):
        for draw in draws:
            yield dict(draw=draw, xi=draw / 100, eligible=9990, zero_first=5)

    monkeypatch.setattr(screen.conditional, "refits", refits)
    monkeypatch.setattr("sys.argv", ["screen", "--dataset_index", "1", "--output_dir", str(tmp_path)])
    screen.main()
    rows = pd.read_csv(tmp_path / "refit_intervals.csv")
    assert rows.loc[0, "validation_rows"] == 9990
    assert rows.loc[0, "status"] == "HEAVY"
    tex = (tmp_path / "dataset_table.tex").read_text()
    assert r"twitter}$^{*}$ & 4549 & 100 & 1.000\%" in tex
    assert "$[0.100, 1.900]$" in tex


def test_incomplete_or_duplicate_shards_fail(tmp_path):
    path = tmp_path / "0_0.csv"
    pd.DataFrame(dict(draw=range(199), dataset="example", xi=1.0)).to_csv(path, index=False)
    for count in (1, 2):
        if count == 2:
            (tmp_path / "0_1.csv").write_bytes(path.read_bytes())
        with pytest.raises(ValueError, match="exactly one"):
            screen.collect(tmp_path, 0, "example", np.ones(100))
