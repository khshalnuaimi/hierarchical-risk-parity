"""Distance metrics for the tree-clustering stage of HRP.

The correlation matrix is turned into a proper distance matrix using the
metric from Lopez de Prado (2016)::

    d_ij = sqrt(0.5 * (1 - rho_ij))

A second-order distance is then computed as the Euclidean distance between
the columns of ``d``, which is what is fed to the hierarchical clustering
routine.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["correlation_distance", "euclidean_distance"]


def correlation_distance(corr: pd.DataFrame) -> pd.DataFrame:
    """Convert a correlation matrix into a distance matrix.

    Uses the metric ``d_ij = sqrt(0.5 * (1 - rho_ij))``, which maps a
    correlation of ``+1`` to distance ``0`` and a correlation of ``-1`` to
    distance ``1``. The result is a valid metric: symmetric, non-negative,
    and zero on the diagonal.

    Parameters
    ----------
    corr : pandas.DataFrame
        Square correlation matrix with matching row and column labels and
        unit diagonal.

    Returns
    -------
    pandas.DataFrame
        Distance matrix with the same labels as ``corr``.

    Notes
    -----
    Floating-point correlations can stray marginally outside ``[-1, 1]``;
    the input is clipped to ``[-1, 1]`` before the transform and the square
    root argument is additionally clipped at zero to keep the result real.
    The diagonal is forced to exactly ``0.0`` so the matrix is a valid
    distance regardless of tiny rounding in the input diagonal.
    """
    c = np.clip(corr.to_numpy(), -1.0, 1.0)
    arg = 0.5 * (1.0 - c)
    arg = np.clip(arg, 0.0, None)
    dist = np.sqrt(arg)
    np.fill_diagonal(dist, 0.0)
    return pd.DataFrame(dist, index=corr.index, columns=corr.columns)


def euclidean_distance(dist: pd.DataFrame) -> pd.DataFrame:
    """Second-order distance: Euclidean distance between columns of ``dist``.

    Each column of the first-order distance matrix is treated as a feature
    vector for an asset; the distance between two assets is the Euclidean
    distance between their columns. This is the input expected by
    :func:`scipy.cluster.hierarchy.linkage` and produces more stable trees
    than clustering the first-order distances directly.

    Parameters
    ----------
    dist : pandas.DataFrame
        First-order distance matrix, e.g. from :func:`correlation_distance`.

    Returns
    -------
    pandas.DataFrame
        Square symmetric matrix of pairwise Euclidean distances between the
        columns of ``dist``, with a zero diagonal.
    """
    d = dist.to_numpy()
    # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b, vectorised over all pairs.
    sq_norms = np.sum(d**2, axis=0)
    gram = d.T @ d
    sq = sq_norms[:, None] + sq_norms[None, :] - 2.0 * gram
    sq = np.clip(sq, 0.0, None)
    second = np.sqrt(sq)
    np.fill_diagonal(second, 0.0)
    return pd.DataFrame(second, index=dist.columns, columns=dist.columns)
