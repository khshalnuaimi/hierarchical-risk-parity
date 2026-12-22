"""HRP study on an S&P 500 sector (five tasks).

A self-contained reproduction of the analysis this package grew out of. Using
public yfinance data since 2010, it walks through:

  Task 1  Condition number of the sector covariance matrix.
  Task 2  HRP on daily returns: dendrogram, weights, annualized Sharpe.
  Task 3  HRP on monthly returns: allocation and Sharpe vs daily.
  Task 4  Rolling 2-year HRP stability (1-year step), first full
          calendar-year start after 2020-01-01.
  Task 5  Single- vs average-linkage comparison.

Run with::

    uv run python examples/02_hrp_study.py --sector "Information Technology"

Figures are written to ``examples/outputs/`` (git-ignored).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.cluster.hierarchy import dendrogram  # noqa: E402

from hrp import hrp_weights, tree_linkage  # noqa: E402
from hrp.cluster import quasi_diag_order  # noqa: E402
from hrp.data import SECTORS, fetch_prices, sector_tickers, to_returns  # noqa: E402
from hrp.distance import correlation_distance, euclidean_distance  # noqa: E402
from hrp.metrics import PERIODS_PER_YEAR, portfolio_returns, sharpe_ratio  # noqa: E402

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


def _hrp_sharpe(returns: pd.DataFrame, periods: int, method: str = "single") -> float:
    """Build an HRP portfolio on ``returns`` and return its annualized Sharpe."""
    weights = hrp_weights(returns.cov(), corr=returns.corr(), method=method)
    port = portfolio_returns(returns, weights)
    return sharpe_ratio(port, periods_per_year=periods)


def task1_condition_number(returns: pd.DataFrame) -> None:
    cov = returns.cov().to_numpy()
    cond = np.linalg.cond(cov)
    print("\n[Task 1] Covariance matrix condition number")
    print(f"  condition number = {cond:,.1f}")
    note = (
        "well-conditioned; Markowitz inversion would be stable"
        if cond < 1e3
        else "ill-conditioned; small estimation errors blow up under "
        "matrix inversion, which is exactly the regime where HRP "
        "(no inversion) is expected to help"
    )
    print(f"  interpretation: {note}")


def task2_daily(returns: pd.DataFrame, sector: str) -> pd.Series:
    print("\n[Task 2] HRP on daily returns")
    corr = returns.corr()
    second = euclidean_distance(correlation_distance(corr))
    weights = hrp_weights(returns.cov(), corr=corr, method="single")
    order = quasi_diag_order(second)
    print("  quasi-diagonal order:", " ".join(order))
    for asset, w in weights.sort_values(ascending=False).items():
        print(f"    {asset:6s} {w:6.2%}")
    port = portfolio_returns(returns, weights)
    sr = sharpe_ratio(port, periods_per_year=PERIODS_PER_YEAR["daily"])
    print(f"  annualized Sharpe (daily) = {sr:.2f}")

    link = tree_linkage(second, method="single")
    fig, ax = plt.subplots(figsize=(11, 5))
    dendrogram(link, labels=list(corr.index), ax=ax, leaf_rotation=90)
    ax.set_title(f"HRP single-linkage dendrogram ({sector}, daily)")
    fig.tight_layout()
    out = OUTPUT_DIR / f"dendrogram_{_slug(sector)}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  saved {out.name}")
    return weights


def task3_monthly(
    returns_daily: pd.DataFrame, prices: pd.DataFrame, sector: str, w_daily: pd.Series
) -> None:
    print("\n[Task 3] HRP on monthly returns vs daily")
    returns_m = to_returns(prices, frequency="monthly")
    corr_m = returns_m.corr()
    w_monthly = hrp_weights(returns_m.cov(), corr=corr_m, method="single")
    port_m = portfolio_returns(returns_m, w_monthly)
    sr_m = sharpe_ratio(port_m, periods_per_year=PERIODS_PER_YEAR["monthly"])
    sr_d = sharpe_ratio(
        portfolio_returns(returns_daily, w_daily),
        periods_per_year=PERIODS_PER_YEAR["daily"],
    )
    print(f"  annualized Sharpe: daily = {sr_d:.2f}, monthly = {sr_m:.2f}")

    comp = pd.DataFrame({"daily": w_daily, "monthly": w_monthly}).fillna(0.0)
    l1 = float((comp["daily"] - comp["monthly"]).abs().sum())
    print(f"  L1 distance between daily and monthly allocations = {l1:.3f}")

    fig, ax = plt.subplots(figsize=(11, 5))
    comp.sort_values("daily", ascending=False).plot.bar(ax=ax)
    ax.set_ylabel("weight")
    ax.set_title(f"HRP weights: daily vs monthly ({sector})")
    fig.tight_layout()
    out = OUTPUT_DIR / f"weights_daily_vs_monthly_{_slug(sector)}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  saved {out.name}")


def task4_rolling(prices: pd.DataFrame, sector: str) -> None:
    print("\n[Task 4] Rolling 2-year HRP stability (1-year step)")
    px = prices.loc["2020-01-01":]
    if px.empty:
        print("  no data since 2020-01-01; skipping")
        return

    rows = []
    starts = pd.date_range(px.index.min(), px.index.max(), freq="YS")
    for start in starts:
        window_end = start + pd.DateOffset(years=2)
        win_px = px.loc[start:window_end]
        if win_px.shape[0] < 252:  # need ~1y+ of daily data
            continue
        rd = to_returns(win_px, frequency="daily")
        rm = to_returns(win_px, frequency="monthly")
        if rd.shape[1] < 2 or rm.shape[0] < 3:
            continue
        rows.append(
            {
                "window": start.strftime("%Y"),
                "sharpe_daily": _hrp_sharpe(rd, PERIODS_PER_YEAR["daily"]),
                "sharpe_monthly": _hrp_sharpe(rm, PERIODS_PER_YEAR["monthly"]),
            }
        )

    if not rows:
        print("  not enough data to form rolling windows; skipping")
        return

    table = pd.DataFrame(rows).set_index("window")
    print(table.round(2).to_string())

    fig, ax = plt.subplots(figsize=(10, 5))
    table.plot(marker="o", ax=ax)
    ax.set_ylabel("annualized Sharpe")
    ax.set_xlabel("window start year")
    ax.set_title(f"Rolling 2-year HRP Sharpe ({sector})")
    ax.axhline(0, color="grey", lw=0.8)
    fig.tight_layout()
    out = OUTPUT_DIR / f"rolling_sharpe_{_slug(sector)}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  saved {out.name}")


def task5_linkage(returns: pd.DataFrame, sector: str) -> None:
    print("\n[Task 5] Single vs average linkage")
    cov, corr = returns.cov(), returns.corr()
    results = {}
    for method in ("single", "average"):
        w = hrp_weights(cov, corr=corr, method=method)
        sr = sharpe_ratio(
            portfolio_returns(returns, w),
            periods_per_year=PERIODS_PER_YEAR["daily"],
        )
        results[method] = w
        print(f"  {method:8s}: annualized Sharpe (daily) = {sr:.2f}")

    comp = pd.DataFrame(results).fillna(0.0)
    l1 = float((comp["single"] - comp["average"]).abs().sum())
    print(f"  L1 distance between single and average allocations = {l1:.3f}")

    fig, ax = plt.subplots(figsize=(11, 5))
    comp.sort_values("single", ascending=False).plot.bar(ax=ax)
    ax.set_ylabel("weight")
    ax.set_title(f"HRP weights: single vs average linkage ({sector})")
    fig.tight_layout()
    out = OUTPUT_DIR / f"linkage_comparison_{_slug(sector)}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  saved {out.name}")


def _slug(text: str) -> str:
    return text.lower().replace(" ", "_")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sector",
        default="Information Technology",
        choices=sorted(SECTORS),
        help="S&P 500 GICS sector to analyse",
    )
    parser.add_argument("--start", default="2010-01-01", help="data start date")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Sector: {args.sector} | start: {args.start}")

    tickers = sector_tickers(args.sector)
    prices = fetch_prices(tickers, start=args.start)
    returns_daily = to_returns(prices, frequency="daily")
    print(
        f"Loaded {returns_daily.shape[0]} days x "
        f"{returns_daily.shape[1]} assets"
    )

    task1_condition_number(returns_daily)
    w_daily = task2_daily(returns_daily, args.sector)
    task3_monthly(returns_daily, prices, args.sector, w_daily)
    task4_rolling(prices, args.sector)
    task5_linkage(returns_daily, args.sector)

    print(f"\nDone. Figures in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
