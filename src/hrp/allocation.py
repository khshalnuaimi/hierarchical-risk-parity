"""Weight allocation: recursive bisection (HRP) and inverse-variance baselines.

The recursive-bisection stage is the heart of HRP. Given the quasi-diagonal
asset order, the sorted list is split in two at each step; each side is
treated as a cluster whose variance is computed from an inverse-variance
sub-portfolio, and the split factor is set so that the lower-variance side
receives the larger allocation. Because every operation is a convex
combination of non-negative weights, the final weights are non-negative and
sum to one without any matrix inversion or optimization.

The inverse-variance, cluster-variance and recursive-bisection steps closely
follow the Python listing published with Lopez de Prado (2016).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .cluster import quasi_diag_order
from .distance import correlation_distance, euclidean_distance

__all__ = [
    "inverse_variance_weights",
    "cluster_var",
    "hrp_weights",
    "equal_weights",
]


def _validate_cov(cov: pd.DataFrame) -> None:
    """Validate a covariance matrix for the allocators.

    Checks that asset labels are unique and that the variance diagonal is
    finite and strictly positive. A zero or non-finite variance breaks the
    inverse-variance reciprocal (and the correlation rescaling), so it is
    rejected up front with a message naming the offending assets.

    Parameters
    ----------
    cov : pandas.DataFrame
        Covariance matrix to validate.

    Raises
    ------
    ValueError
        If labels are duplicated, or any variance is ``<= 0`` or non-finite.
    """
    if cov.shape[0] != cov.shape[1]:
        raise ValueError(
            f"covariance matrix must be square; got shape {cov.shape}"
        )
    if not cov.index.equals(cov.columns):
        raise ValueError(
            "covariance row and column labels must match and be in the same "
            "order"
        )

    labels = cov.index
    if labels.has_duplicates:
        dupes = labels[labels.duplicated()].unique().tolist()
        raise ValueError(f"duplicate asset labels are not allowed: {dupes}")

    var = np.diag(cov.to_numpy())
    bad_mask = ~np.isfinite(var) | (var <= 0.0)
    if bad_mask.any():
        bad = [str(labels[i]) for i in np.flatnonzero(bad_mask)]
        raise ValueError(
            "covariance diagonal must be finite and strictly positive; "
            f"offending assets: {bad}"
        )


def inverse_variance_weights(cov: pd.DataFrame) -> pd.Series:
    """Inverse-variance portfolio (IVP) weights.

    Each asset receives weight proportional to the reciprocal of its variance
    (the diagonal of ``cov``); weights are then normalised to sum to one. This
    ignores correlations and serves as the within-cluster allocator inside
    HRP as well as a standalone baseline.

    Parameters
    ----------
    cov : pandas.DataFrame
        Covariance matrix. Only the diagonal is used.

    Returns
    -------
    pandas.Series
        Weights indexed by asset, summing to one.

    Raises
    ------
    ValueError
        If asset labels are duplicated, or any variance is ``<= 0`` or
        non-finite.
    """
    _validate_cov(cov)
    ivp = 1.0 / np.diag(cov.to_numpy())
    ivp /= ivp.sum()
    return pd.Series(ivp, index=cov.index)


def cluster_var(cov: pd.DataFrame, items: list[str]) -> float:
    """Variance of an inverse-variance sub-portfolio over ``items``.

    Builds IVP weights restricted to ``items`` and returns the resulting
    portfolio variance ``w' Sigma w``. This is the cluster-variance term used
    to set the split factor in recursive bisection.

    Parameters
    ----------
    cov : pandas.DataFrame
        Full covariance matrix.
    items : list of str
        Labels of the assets in the cluster.

    Returns
    -------
    float
        The cluster variance.
    """
    cov_slice = cov.loc[items, items]
    w = inverse_variance_weights(cov_slice).to_numpy()
    return float(w @ cov_slice.to_numpy() @ w)


def hrp_weights(
    cov: pd.DataFrame,
    corr: pd.DataFrame | None = None,
    method: str = "single",
) -> pd.Series:
    """Hierarchical Risk Parity portfolio weights.

    Runs the full three-stage HRP algorithm of Lopez de Prado (2016):

    1. Tree clustering of the correlation matrix via the distance metric
       ``d = sqrt(0.5 (1 - rho))`` and its second-order Euclidean distance.
    2. Quasi-diagonalization of the covariance matrix using the linkage tree.
    3. Recursive bisection, allocating by inverse cluster variance.

    Parameters
    ----------
    cov : pandas.DataFrame
        Covariance matrix of asset returns.
    corr : pandas.DataFrame, optional
        Correlation matrix. If omitted it is derived from ``cov``.
    method : str, optional
        Linkage method for the clustering stage, defaults to ``"single"``.

    Returns
    -------
    pandas.Series
        Weights indexed by asset, all non-negative and summing to one,
        ordered as in the original ``cov`` columns.

    Raises
    ------
    ValueError
        If ``cov`` has no columns, has duplicate labels, or has a
        non-positive / non-finite variance on its diagonal.
    """
    n = cov.shape[1]
    if n == 0:
        raise ValueError("hrp_weights requires at least one asset")

    _validate_cov(cov)

    # A single asset takes the whole budget; scipy linkage on an empty
    # condensed distance matrix would otherwise crash, so short-circuit it.
    if n == 1:
        return pd.Series([1.0], index=cov.index)

    if corr is None:
        corr = _cov_to_corr(cov)

    # Stage 1 + 2: cluster, then read off the quasi-diagonal order.
    dist = correlation_distance(corr)
    second = euclidean_distance(dist)
    sorted_items = quasi_diag_order(second, method=method)

    # Stage 3: recursive bisection.
    weights = pd.Series(1.0, index=sorted_items)
    clusters = [sorted_items]
    while clusters:
        # Split every multi-asset cluster into two contiguous halves.
        # Singletons are not split and carry their final weight.
        next_level: list[list[str]] = []
        for cluster in clusters:
            if len(cluster) <= 1:
                continue
            half = len(cluster) // 2
            left, right = cluster[:half], cluster[half:]

            var_left = cluster_var(cov, left)
            var_right = cluster_var(cov, right)
            # Allocate more to the lower-variance side.
            alpha = 1.0 - var_left / (var_left + var_right)
            weights[left] *= alpha
            weights[right] *= 1.0 - alpha

            next_level.extend([left, right])
        clusters = next_level

    return weights.reindex(cov.index)


def equal_weights(cov: pd.DataFrame) -> pd.Series:
    """Equal-weight (1/N) portfolio, a naive diversification baseline.

    Parameters
    ----------
    cov : pandas.DataFrame
        Covariance matrix; only the labels are used.

    Returns
    -------
    pandas.Series
        Equal weights indexed by asset, summing to one.
    """
    n = cov.shape[0]
    return pd.Series(1.0 / n, index=cov.index)


def _cov_to_corr(cov: pd.DataFrame) -> pd.DataFrame:
    """Derive a correlation matrix from a covariance matrix."""
    std = np.sqrt(np.diag(cov.to_numpy()))
    corr = cov.to_numpy() / np.outer(std, std)
    corr = np.clip(corr, -1.0, 1.0)
    return pd.DataFrame(corr, index=cov.index, columns=cov.columns)
