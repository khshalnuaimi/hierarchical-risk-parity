"""Tests for the data layer's documented missing-data policy.

These exercise ``to_returns`` directly on an in-memory price panel, so they
need no network access.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from hrp.data import to_returns


def _price_panel_with_gap() -> pd.DataFrame:
    """A 6-day, 3-ticker price panel with one interior NaN in column B."""
    idx = pd.date_range("2020-01-01", periods=6, freq="D")
    return pd.DataFrame(
        {
            "A": [100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
            "B": [50.0, 51.0, np.nan, 53.0, 54.0, 55.0],
            "C": [10.0, 10.5, 11.0, 11.5, 12.0, 12.5],
        },
        index=idx,
    )


def test_to_returns_drops_rows_with_any_nan():
    # pct_change turns the interior NaN in B into NaNs spanning two rows; the
    # documented policy drops every row containing a NaN, leaving a fully
    # observed return panel.
    prices = _price_panel_with_gap()
    returns = to_returns(prices, frequency="daily")
    assert not returns.isna().any().any()
    # 6 prices -> at most 5 return rows; the NaN gap removes two more.
    assert returns.shape[0] == 3
    assert list(returns.columns) == ["A", "B", "C"]


def test_to_returns_clean_panel_drops_only_first_row():
    prices = _price_panel_with_gap().drop(columns=["B"])
    returns = to_returns(prices, frequency="daily")
    assert not returns.isna().any().any()
    assert returns.shape[0] == prices.shape[0] - 1
