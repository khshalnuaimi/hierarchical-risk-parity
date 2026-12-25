# Hierarchical Risk Parity

A Python implementation of Hierarchical Risk Parity (HRP), the portfolio-construction method of López de Prado (2016).

[![Tests](https://github.com/khshalnuaimi/hierarchical-risk-parity/actions/workflows/tests.yml/badge.svg)](https://github.com/khshalnuaimi/hierarchical-risk-parity/actions/workflows/tests.yml)
![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)
![Build from source](https://img.shields.io/badge/build-from%20source-informational.svg)

## Overview

Mean-variance optimization has a well-known weakness: it inverts the covariance matrix. When assets are correlated, that matrix is close to singular, its condition number explodes, and tiny errors in the estimated returns or covariances turn into large, unstable swings in the optimal weights. The "optimal" portfolio ends up concentrated and fragile, and it can underperform a naive 1/N split out of sample.

HRP avoids the inversion entirely. Instead of treating all assets as competing in one flat optimization, it uses the correlation matrix to build a tree of relationships, groups similar assets into clusters, and allocates capital down that tree. Risk is split between clusters at each level, then within each cluster, so highly correlated assets share a budget rather than fighting each other for it. The result is a diversified, fully invested, long-only portfolio. López de Prado (2016) reports that it is more robust to estimation error.

This repository implements the three stages of the algorithm following the paper, with the inverse-variance and equal-weight portfolios as baselines and a small set of performance metrics for comparison. The core HRP code is deliberately dependency-light — NumPy, pandas, and SciPy do all the work. The bundled examples add matplotlib (for the figures), yfinance (to pull prices), and pyarrow (for the Parquet price cache); these are convenience dependencies for the demos, not requirements of the algorithm itself.

## The algorithm

HRP runs in three stages.

1. **Tree clustering.** Convert the correlation matrix `C` into a distance matrix using

   ```
   d_ij = sqrt(0.5 * (1 - rho_ij))
   ```

   so that perfectly correlated assets are distance 0 apart and perfectly anti-correlated assets are distance 1 apart. A second-order distance — the Euclidean distance between the columns of `d` — is then fed to hierarchical (single-linkage by default) clustering to produce a linkage tree.

2. **Quasi-diagonalization.** Reorder the rows and columns of the covariance matrix following the linkage tree, so that similar assets sit next to each other and the largest values line up along the diagonal. This makes the matrix block-diagonal in structure without any inversion. SciPy's `leaves_list` reads the leaf order from the tree.

3. **Recursive bisection.** Walk top-down through the sorted asset list, splitting it in two at each step. Each side is treated as a cluster whose variance comes from an inverse-variance sub-portfolio; the split factor is set so the lower-variance side receives more capital. Because every step is a convex combination of non-negative weights, the final weights are all non-negative and sum to one.

## Install

```bash
git clone https://github.com/khshalnuaimi/hierarchical-risk-parity.git
cd hierarchical-risk-parity
uv sync
```

`uv sync` creates the virtual environment and installs the core package (NumPy, pandas, SciPy only). To run the bundled examples — which fetch prices and draw figures — install the `examples` extra:

```bash
uv sync --extra examples   # matplotlib, yfinance, pyarrow
uv sync --extra dev        # test + lint + type tooling (includes examples)
```

## Quickstart

```python
from hrp import hrp_weights, sharpe_ratio
from hrp.data import fetch_prices, sector_tickers, to_returns
from hrp.metrics import portfolio_returns

prices = fetch_prices(sector_tickers("Information Technology"), start="2015-01-01")
returns = to_returns(prices, frequency="daily")

weights = hrp_weights(returns.cov(), corr=returns.corr())
print(weights.sort_values(ascending=False))

portfolio = portfolio_returns(returns, weights)
print(f"Annualized Sharpe: {sharpe_ratio(portfolio):.2f}")
```

## The study

`examples/02_hrp_study.py` reproduces the analysis this package grew out of, on a configurable S&P 500 sector (default: Information Technology) using public data requested from `yfinance` from 2010-01-01 (the usable panel can start later; see Results). Run it with `uv run python examples/02_hrp_study.py --sector "Information Technology"`. It works through five tasks:

1. **Condition number** of the sector covariance matrix on daily returns — a direct measure of how ill-conditioned the matrix is, and therefore how much Markowitz would struggle.
2. **HRP on daily returns** — the clustering dendrogram, the resulting weights, and the annualized Sharpe ratio.
3. **HRP on monthly returns** — the same construction at a lower frequency, compared against the daily allocation and Sharpe.
4. **Rolling stability** — HRP rebuilt on overlapping 2-year windows (1-year step) starting in January of each year from 2021, tracking how the Sharpe ratio moves through different market regimes for both daily and monthly data.
5. **Linkage comparison** — single versus average linkage, showing how the choice of linkage method shifts the allocation.

The `--sector` argument accepts any of the sectors defined in `hrp.data.SECTORS`. Prices are pulled once via `yfinance` and cached as Parquet under a local `data/` directory (or a per-user cache dir if the install is read-only), keyed by a stable SHA-1 digest of the ticker set and date range, so repeated runs do not re-hit the network. A cached panel is not updated automatically. Delete `data/` or pass `use_cache=False` to refresh it. The missing-data policy is conservative: any all-NaN column (a ticker with no data over the window) is dropped, then any row with a remaining NaN is dropped, leaving a fully observed panel; returns then drop the first (NaN) period.

## Results

The figures and numbers below come from an actual run of the example scripts on
the Information Technology sector (15 tickers, 3,515 trading days), pulled live
via `yfinance` in June 2026. Data were requested from 2010-01-01, but only days
with a price for every ticker are kept, so the panel cannot start before the last
of the 15 was listed (NOW, June 2012). Markets move, so re-running
later will shift the exact values; the structure of the findings is what
matters. Regenerate everything with `uv run python examples/02_hrp_study.py`.

**All Sharpe ratios below are in-sample.** In each task, and in each rolling
window, the weights are estimated and evaluated on the same returns, with no
transaction costs and a zero risk-free rate. They describe the fitted portfolios;
they are not evidence of out-of-sample performance.

**Task 1 — Condition number.** The IT-sector daily covariance matrix has a
condition number of about **38.8**. That is well-conditioned, so Markowitz
inversion would be stable for this particular universe. Any advantage HRP might
have in handling estimation error would be expected in larger, more correlated,
more ill-conditioned universes, not in a single sector with 15 assets.

**Task 2 — HRP on daily returns.** The single-linkage allocation is led by the
mature, lower-volatility names (ACN 12.4%, IBM 11.9%, CSCO 11.6%, ORCL 10.5%)
and tapers down to the high-volatility growth names (NVDA 3.0%, AMD 2.4%). The
annualized Sharpe ratio is **0.99**. The dendrogram (from the same
run) and a standalone weight bar chart (from `examples/01_quickstart.py`, which
uses the same IT universe and single linkage but starts in 2015, so its bars are
in the same spirit but not numerically identical to the figures above):

![HRP single-linkage dendrogram (IT sector, daily)](docs/assets/dendrogram_information_technology.png)

![HRP weights (IT sector, 2015-onwards quickstart)](docs/assets/quickstart_weights.png)

**Task 3 — Daily vs monthly.** Rebuilding HRP on monthly returns lifts the
annualized Sharpe from **0.99 (daily)** to **1.17 (monthly)** — lower-frequency
returns are less noisy, which tends to flatter the realized Sharpe. The two
allocations differ by an L1 distance of **0.287** (out of a maximum of 2.0), so
the broad picture is stable across frequencies but not identical:

![HRP weights: daily vs monthly (IT sector)](docs/assets/weights_daily_vs_monthly_information_technology.png)

**Task 4 — Rolling stability.** HRP rebuilt on overlapping 2-year windows
(1-year step), starting in 2021, shows the Sharpe ratio tracking the market regime
rather than the method breaking down — it dips through the 2021–2022 windows,
peaks in the 2023 window, then eases off. The 2025 window is partial (the data
end in June 2026):

| window start | Sharpe (daily) | Sharpe (monthly) |
|:---:|:---:|:---:|
| 2021 | 0.35 | 0.07 |
| 2022 | 0.46 | 0.57 |
| 2023 | 1.83 | 1.85 |
| 2024 | 1.03 | 1.27 |
| 2025 | 0.50 | 0.29 |

![Rolling 2-year HRP Sharpe (IT sector)](docs/assets/rolling_sharpe_information_technology.png)

**Task 5 — Linkage comparison.** Switching from single to average linkage moves
the allocation by an L1 distance of **0.154** and nudges the annualized Sharpe
from **0.99 (single)** to **1.02 (average)** — a small, second-order effect on
this universe rather than a regime change:

![HRP weights: single vs average linkage (IT sector)](docs/assets/linkage_comparison_information_technology.png)

## References

- López de Prado, M. (2016). Building Diversified Portfolios that Outperform Out of Sample. *The Journal of Portfolio Management*, 42(4), 59–69. https://doi.org/10.3905/jpm.2016.42.4.059
- Jansen, S. (2020). *Machine Learning for Algorithmic Trading* (2nd ed.). Packt Publishing. A practical learning resource that walks through HRP among other portfolio methods.

## Citation

If you use this code, please cite it via the metadata in [`CITATION.cff`](CITATION.cff).

## License

MIT — see [`LICENSE`](LICENSE). Prices come from Yahoo Finance through yfinance and are not included in this repository. The MIT License covers only the code. Use of the data is subject to Yahoo's terms. yfinance is not affiliated with Yahoo.

---

A Python implementation of Hierarchical Risk Parity, based on work I first did for my MSc Financial Machine Learning course (Khalifa University, 2023). Algorithm: López de Prado (2016). SciPy supplies the hierarchical clustering and the leaf order. The inverse-variance, cluster-variance and recursive-bisection steps closely follow the Python listing published with López de Prado (2016).
