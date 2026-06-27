"""Portfolio performance metrics and annualization helpers.

All return inputs are simple (arithmetic) period returns unless stated
otherwise. Annualization uses the standard square-root-of-time rule with a
configurable number of periods per year (252 for daily, 12 for monthly).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "PERIODS_PER_YEAR",
    "portfolio_returns",
    "portfolio_volatility",
    "annualized_return",
    "annualized_volatility",
    "sharpe_ratio",
]

#: Conventional number of return periods per year for common frequencies.
PERIODS_PER_YEAR: dict[str, int] = {"daily": 252, "monthly": 12, "weekly": 52}


def portfolio_returns(returns: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """Time series of portfolio returns for a fixed weight vector.

    Parameters
    ----------
    returns : pandas.DataFrame
        Per-period asset returns, assets in columns.
    weights : pandas.Series
        Portfolio weights indexed by asset; aligned to ``returns`` columns.

    Returns
    -------
    pandas.Series
        Per-period portfolio returns.
    """
    aligned = weights.reindex(returns.columns).fillna(0.0)
    return returns @ aligned


def portfolio_volatility(cov: pd.DataFrame, weights: pd.Series) -> float:
    """Per-period portfolio volatility ``sqrt(w' Sigma w)``.

    Parameters
    ----------
    cov : pandas.DataFrame
        Covariance matrix of asset returns (same frequency as desired output).
    weights : pandas.Series
        Portfolio weights indexed by asset.

    Returns
    -------
    float
        Standard deviation of the portfolio return per period.
    """
    w = weights.reindex(cov.index).fillna(0.0).to_numpy()
    return float(np.sqrt(w @ cov.to_numpy() @ w))


def annualized_return(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Geometric annualized return from a series of period returns.

    Parameters
    ----------
    returns : pandas.Series
        Per-period simple returns.
    periods_per_year : int, optional
        Number of periods in a year (252 daily, 12 monthly).

    Returns
    -------
    float
        Compound annual growth rate.
    """
    n = returns.shape[0]
    if n == 0:
        return float("nan")
    growth = float((1.0 + returns).prod())
    return growth ** (periods_per_year / n) - 1.0


def annualized_volatility(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Annualized volatility via the square-root-of-time rule.

    Parameters
    ----------
    returns : pandas.Series
        Per-period simple returns.
    periods_per_year : int, optional
        Number of periods in a year.

    Returns
    -------
    float
        Annualized standard deviation of returns.
    """
    return float(returns.std(ddof=1) * np.sqrt(periods_per_year))


def sharpe_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    """Annualized Sharpe ratio of a return series.

    Computes the per-period excess return over a per-period risk-free rate,
    then annualizes mean and volatility by ``periods_per_year`` and
    ``sqrt(periods_per_year)`` respectively.

    Parameters
    ----------
    returns : pandas.Series
        Per-period simple returns.
    risk_free_rate : float, optional
        Annual risk-free rate, converted to per-period internally. Defaults
        to zero.
    periods_per_year : int, optional
        Number of periods in a year.

    Returns
    -------
    float
        Annualized Sharpe ratio, or ``nan`` if volatility is zero.
    """
    rf_per_period = risk_free_rate / periods_per_year
    excess = returns - rf_per_period
    vol = excess.std(ddof=1)
    if vol == 0 or np.isnan(vol):
        return float("nan")
    return float(excess.mean() / vol * np.sqrt(periods_per_year))
