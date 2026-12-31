"""Integration checks for the optional dataset audit."""

import numpy as np
import pandas as pd
import pytest

from scoringbench.univariate.tail import screen


def test_standalone_table(tmp_path, monkeypatch):
    y = pd.Series([0.0] * 30 + [1.0] * 70)
    monkeypatch.setattr(screen, "load_tail_dataset", lambda ds: (None, y))

    def refits(X, target, *, index, draws):
        for draw in draws:
            yield dict(draw=draw, xi=draw / 100, eligible=9, zero_first=5)

    monkeypatch.setattr(screen.conditional, "refits", refits)
    monkeypatch.setattr("sys.argv", ["screen", "--dataset_index", "1", "--output_dir", str(tmp_path)])
    screen.main()
    rows = pd.read_csv(tmp_path / "refit_intervals.csv")
    assert rows.loc[0, "test_rows"] == 9
    assert rows.loc[0, "status"] == "HEAVY"
    tex = (tmp_path / "dataset_table.tex").read_text()
    assert r"twitter}$^{*}$ & 4549 & 100 & 30.000\%" in tex
    assert "$[0.100, 1.900]$" in tex


def test_incomplete_or_duplicate_shards_fail(tmp_path):
    path = tmp_path / "0_0.csv"
    pd.DataFrame(dict(draw=range(199), dataset="example", xi=1.0)).to_csv(path, index=False)
    for count in (1, 2):
        if count == 2:
            (tmp_path / "0_1.csv").write_bytes(path.read_bytes())
        with pytest.raises(ValueError, match="exactly one"):
            screen.collect(tmp_path, 0, "example", np.ones(100))


@pytest.mark.parametrize("lower, status", [(0.05, "inconclusive"), (0.05001, "HEAVY")])
def test_screen_uses_unrounded_lower_endpoint(lower, status):
    draws = pd.DataFrame({"draw": range(200), "xi": [0.4] + [lower] * 10 + [0.5] * 189})
    assert screen.conditional.summarize(draws, np.ones(100))["status"] == status
