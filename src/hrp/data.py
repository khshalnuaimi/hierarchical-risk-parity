"""Price-data loading and return computation.

Prices are downloaded once via :mod:`yfinance` and cached as Parquet under a
local ``data/`` directory (git-ignored), so repeated runs and the test suite
do not hit the network. A small built-in map of S&P 500 sector tickers keeps
the examples self-contained without bundling a constituents file.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pandas as pd

__all__ = ["SECTORS", "fetch_prices", "to_returns", "sector_tickers"]

# Default project data directory (sibling of the package root). When the
# package is installed read-only this directory may not be writable, so the
# cache falls back to a per-user cache dir (see ``_resolve_cache_dir``).
_DATA_DIR = Path(__file__).resolve().parents[2] / "data"
_USER_CACHE_DIR = (
    Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "hrp"
)


def _resolve_cache_dir(cache_dir: Path | str | None) -> Path:
    """Return a writable cache directory.

    Prefers the caller's ``cache_dir`` (or the project ``data/`` default).
    If that location cannot be created or written to — e.g. the package was
    installed read-only — falls back to a per-user cache directory under
    ``$XDG_CACHE_HOME`` (or ``~/.cache``).
    """
    preferred = Path(cache_dir) if cache_dir is not None else _DATA_DIR
    try:
        preferred.mkdir(parents=True, exist_ok=True)
        if os.access(preferred, os.W_OK):
            return preferred
    except OSError:
        pass
    return _USER_CACHE_DIR

#: A compact, illustrative slice of liquid S&P 500 names per GICS sector.
#: Not an exhaustive constituents list; enough to demonstrate HRP per sector.
SECTORS: dict[str, list[str]] = {
    "Information Technology": [
        "AAPL", "MSFT", "NVDA", "AVGO", "ORCL", "CRM", "ADBE", "AMD",
        "CSCO", "ACN", "INTC", "QCOM", "TXN", "IBM", "NOW",
    ],
    "Financials": [
        "BRK-B", "JPM", "V", "MA", "BAC", "WFC", "GS", "MS",
        "AXP", "BLK", "C", "SCHW", "SPGI", "CB", "PGR",
    ],
    "Health Care": [
        "LLY", "UNH", "JNJ", "MRK", "ABBV", "TMO", "ABT", "DHR",
        "PFE", "AMGN", "BMY", "MDT", "GILD", "CVS", "ISRG",
    ],
    "Consumer Discretionary": [
        "AMZN", "TSLA", "HD", "MCD", "NKE", "LOW", "SBUX", "BKNG",
        "TJX", "GM", "F", "MAR", "ORLY", "CMG", "ROST",
    ],
    "Energy": [
        "XOM", "CVX", "COP", "EOG", "SLB", "MPC", "PSX", "VLO",
        "OXY", "WMB", "KMI", "HES", "DVN", "BKR", "HAL",
    ],
}


def sector_tickers(sector: str) -> list[str]:
    """Return the demo ticker list for a named GICS sector.

    Parameters
    ----------
    sector : str
        One of the keys of :data:`SECTORS`.

    Returns
    -------
    list of str
        Ticker symbols for the sector.

    Raises
    ------
    KeyError
        If ``sector`` is not a known sector.
    """
    if sector not in SECTORS:
        raise KeyError(
            f"unknown sector {sector!r}; choose one of {sorted(SECTORS)}"
        )
    return list(SECTORS[sector])


def fetch_prices(
    tickers: list[str],
    start: str = "2010-01-01",
    end: str | None = None,
    cache_dir: Path | str | None = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Download (and cache) adjusted close prices for ``tickers``.

    On the first call the prices are pulled from Yahoo Finance and written to
    a Parquet cache keyed by the ticker set and date range. Subsequent calls
    read the cache and avoid the network. A cached panel is not updated, even
    with ``end=None``: delete the cached file or pass ``use_cache=False`` to
    download current data.

    Parameters
    ----------
    tickers : list of str
        Ticker symbols to download.
    start : str, optional
        Start date (``YYYY-MM-DD``). Defaults to ``"2010-01-01"``.
    end : str, optional
        End date; ``None`` means up to the most recent available data.
    cache_dir : pathlib.Path or str, optional
        Directory for the Parquet cache. Defaults to the project ``data/``;
        if that is not writable (e.g. a read-only install) the cache falls
        back to a per-user directory under ``$XDG_CACHE_HOME`` / ``~/.cache``.
    use_cache : bool, optional
        If ``True`` (default), read from / write to the cache.

    Returns
    -------
    pandas.DataFrame
        Adjusted close prices, dates on the index, tickers in columns.

    Notes
    -----
    Missing-data policy: any column that is entirely NaN (a ticker with no
    data over the window) is dropped, then any row containing a remaining NaN
    is dropped, leaving a fully observed price panel. The cache key is a
    stable SHA-1 digest of the sorted ticker set and the date range, so cache
    filenames are reproducible across runs and processes.

    Raises
    ------
    RuntimeError
        If no price data could be retrieved.
    """
    cache_dir = _resolve_cache_dir(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = "_".join(sorted(tickers))
    # Stable across runs/processes (builtin hash is salted per process).
    digest = hashlib.sha1(f"{key}|{start}|{end}".encode()).hexdigest()[:16]
    cache_path = cache_dir / f"prices_{digest}.parquet"

    if use_cache and cache_path.exists():
        return pd.read_parquet(cache_path)

    import yfinance as yf  # imported lazily so tests need no network

    raw = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
    )
    if raw is None or raw.empty:
        raise RuntimeError("yfinance returned no data for the requested tickers")

    # With auto_adjust=True the adjusted price is in the "Close" field.
    prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=tickers[0])
    prices = prices.dropna(axis=1, how="all").dropna(axis=0, how="any")

    if use_cache:
        prices.to_parquet(cache_path)
    return prices


def to_returns(prices: pd.DataFrame, frequency: str = "daily") -> pd.DataFrame:
    """Convert a price panel to simple returns at the requested frequency.

    Parameters
    ----------
    prices : pandas.DataFrame
        Adjusted close prices, dates on the index.
    frequency : str, optional
        ``"daily"`` (default) uses prices as-is; ``"monthly"`` resamples to
        month-end before differencing; ``"weekly"`` resamples to week-end.

    Returns
    -------
    pandas.DataFrame
        Simple returns with the first (NaN) row dropped.

    Notes
    -----
    Missing-data policy: returns are computed with ``pct_change`` without
    filling gaps (``fill_method=None``, the same on every pandas) and any row
    containing a NaN (the first period, plus any gap introduced by
    resampling) is dropped, so the returned panel is fully observed.

    Raises
    ------
    ValueError
        If ``frequency`` is not recognised.
    """
    resample_rule = {"daily": None, "weekly": "W", "monthly": "ME"}
    if frequency not in resample_rule:
        raise ValueError(
            f"unknown frequency {frequency!r}; choose from "
            f"{sorted(resample_rule)}"
        )
    rule = resample_rule[frequency]
    px = prices if rule is None else prices.resample(rule).last()
    return px.pct_change(fill_method=None).dropna(how="any")
