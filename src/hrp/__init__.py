"""Hierarchical Risk Parity (HRP) from scratch.

A clean, from-scratch implementation of Marcos Lopez de Prado's Hierarchical
Risk Parity portfolio construction (2016), plus the standard inverse-variance
and equal-weight baselines and a few performance helpers. The core depends
only on numpy, pandas, and scipy; the examples add matplotlib and yfinance.

The public API is intentionally small::

    from hrp import hrp_weights, inverse_variance_weights, sharpe_ratio

See the README for the algorithm description and a worked example.
"""

from __future__ import annotations

from .allocation import (
    cluster_var,
    equal_weights,
    hrp_weights,
    inverse_variance_weights,
)
from .cluster import get_quasi_diag, quasi_diag_order, tree_linkage
from .distance import correlation_distance, euclidean_distance
from .metrics import (
    PERIODS_PER_YEAR,
    annualized_return,
    annualized_volatility,
    portfolio_returns,
    portfolio_volatility,
    sharpe_ratio,
)

__version__ = "0.1.0"

__all__ = [
    # allocation
    "hrp_weights",
    "inverse_variance_weights",
    "equal_weights",
    "cluster_var",
    # cluster
    "tree_linkage",
    "get_quasi_diag",
    "quasi_diag_order",
    # distance
    "correlation_distance",
    "euclidean_distance",
    # metrics
    "sharpe_ratio",
    "portfolio_returns",
    "portfolio_volatility",
    "annualized_return",
    "annualized_volatility",
    "PERIODS_PER_YEAR",
    "__version__",
]
