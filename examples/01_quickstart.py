"""Quickstart: fetch a handful of tickers and build an HRP portfolio.

Run with::

    uv run python examples/01_quickstart.py

Downloads ~15 Information Technology tickers (cached to ``data/``), computes
HRP weights, prints them, and saves a dendrogram and a weights bar chart to
``examples/outputs/``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend so the script runs anywhere
import matplotlib.pyplot as plt  # noqa: E402
from scipy.cluster.hierarchy import dendrogram  # noqa: E402

from hrp import hrp_weights, sharpe_ratio, tree_linkage  # noqa: E402
from hrp.cluster import quasi_diag_order  # noqa: E402
from hrp.data import fetch_prices, sector_tickers, to_returns  # noqa: E402
from hrp.distance import correlation_distance, euclidean_distance  # noqa: E402
from hrp.metrics import portfolio_returns  # noqa: E402

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    tickers = sector_tickers("Information Technology")
    prices = fetch_prices(tickers, start="2015-01-01")
    returns = to_returns(prices, frequency="daily")
    print(f"Loaded {returns.shape[0]} days x {returns.shape[1]} assets")

    cov = returns.cov()
    corr = returns.corr()

    weights = hrp_weights(cov, corr=corr)
    print("\nHRP weights:")
    for asset, w in weights.sort_values(ascending=False).items():
        print(f"  {asset:6s} {w:6.2%}")

    port = portfolio_returns(returns, weights)
    print(f"\nAnnualized Sharpe (daily, rf=0): {sharpe_ratio(port):.2f}")

    # Dendrogram from the same clustering HRP uses internally.
    second = euclidean_distance(correlation_distance(corr))
    link = tree_linkage(second, method="single")
    order = quasi_diag_order(second, method="single")
    print("\nQuasi-diagonal order:", " ".join(order))

    fig, ax = plt.subplots(figsize=(10, 5))
    dendrogram(link, labels=list(corr.index), ax=ax, leaf_rotation=90)
    ax.set_title("HRP single-linkage dendrogram (IT sector)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "quickstart_dendrogram.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    weights.sort_values(ascending=False).plot.bar(ax=ax)
    ax.set_ylabel("weight")
    ax.set_title("HRP weights (IT sector)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "quickstart_weights.png", dpi=150)
    plt.close(fig)

    print(f"\nFigures written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
