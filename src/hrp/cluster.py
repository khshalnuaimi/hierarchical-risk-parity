"""Tree clustering and quasi-diagonalization for HRP.

This module wraps SciPy's hierarchical clustering and leaf ordering. The leaf
order is the quasi-diagonalization step: it reorders assets so that similar
ones sit next to each other, placing the largest covariances along the
diagonal.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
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

    Reads the leaves of the tree from left to right with SciPy's
    :func:`~scipy.cluster.hierarchy.leaves_list`. That order places correlated
    assets next to one another, so the reordered covariance matrix is
    quasi-diagonal.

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
    return [int(leaf) for leaf in leaves_list(link)]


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
