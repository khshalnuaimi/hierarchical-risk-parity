"""Tree clustering and quasi-diagonalization for HRP.

This module wraps SciPy's hierarchical clustering and implements the
quasi-diagonalization step that reorders assets so that similar ones sit
next to each other, placing the largest covariances along the diagonal.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

__all__ = ["tree_linkage", "get_quasi_diag", "quasi_diag_order"]

# Linkage methods accepted by SciPy that make sense for HRP.
_VALID_METHODS = {"single", "complete", "average", "ward", "centroid", "median"}


def tree_linkage(dist: pd.DataFrame, method: str = "single") -> np.ndarray:
    """Hierarchical clustering linkage matrix from a distance matrix.

    Parameters
    ----------
    dist : pandas.DataFrame
        Square symmetric distance matrix with a zero diagonal, typically the
        second-order distance from
        :func:`hrp.distance.euclidean_distance`.
    method : str, optional
        Linkage method passed to :func:`scipy.cluster.hierarchy.linkage`.
        Defaults to ``"single"`` as in Lopez de Prado (2016).

    Returns
    -------
    numpy.ndarray
        The ``(n - 1) x 4`` linkage matrix produced by SciPy.

    Raises
    ------
    ValueError
        If ``method`` is not a recognised linkage method.
    """
    if method not in _VALID_METHODS:
        raise ValueError(
            f"unknown linkage method {method!r}; choose one of "
            f"{sorted(_VALID_METHODS)}"
        )
    # squareform converts the full matrix to the condensed form SciPy expects.
    condensed = squareform(dist.to_numpy(), checks=False)
    return linkage(condensed, method=method)


def get_quasi_diag(link: np.ndarray) -> list[int]:
    """Return the leaf order induced by a linkage tree (quasi-diagonalization).

    Walks the SciPy linkage matrix from the root and recursively replaces each
    cluster id with its two children until only original leaves remain. The
    resulting order places correlated assets adjacent to one another, so the
    reordered covariance matrix is quasi-diagonal.

    Parameters
    ----------
    link : numpy.ndarray
        Linkage matrix from :func:`tree_linkage` (or SciPy directly), with
        shape ``(n - 1, 4)``.

    Returns
    -------
    list of int
        A permutation of ``range(n)`` giving the leaf order.
    """
    link = link.astype(int)
    n_items = int(link[-1, 3])  # number of original leaves
    # Start from the two children of the root cluster.
    sort_ix = pd.Series([int(link[-1, 0]), int(link[-1, 1])])

    while sort_ix.max() >= n_items:
        # Re-index so we can insert expanded children in place.
        sort_ix.index = range(0, sort_ix.shape[0] * 2, 2)
        clusters = sort_ix[sort_ix >= n_items]  # find non-leaf cluster ids
        i = clusters.index
        j = clusters.to_numpy() - n_items
        sort_ix[i] = link[j, 0]  # replace with left child
        df_right = pd.Series(link[j, 1], index=i + 1)  # right child
        sort_ix = pd.concat([sort_ix, df_right])
        sort_ix = sort_ix.sort_index()
        sort_ix.index = range(sort_ix.shape[0])

    return sort_ix.tolist()


def quasi_diag_order(dist: pd.DataFrame, method: str = "single") -> list[str]:
    """Convenience wrapper: distance matrix in, ordered labels out.

    Parameters
    ----------
    dist : pandas.DataFrame
        Second-order distance matrix.
    method : str, optional
        Linkage method, defaults to ``"single"``.

    Returns
    -------
    list of str
        Asset labels in quasi-diagonal order.
    """
    link = tree_linkage(dist, method=method)
    order = get_quasi_diag(link)
    return [dist.index[i] for i in order]
