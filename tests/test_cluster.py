"""Tests for clustering and quasi-diagonalization."""

from __future__ import annotations

import numpy as np
import pandas as pd

from hrp.cluster import get_quasi_diag, quasi_diag_order, tree_linkage
from hrp.distance import correlation_distance, euclidean_distance


def _block_corr() -> pd.DataFrame:
    """Two tight blocks {A,B,C} and {D,E} that should cluster together."""
    rng = np.random.default_rng(1)
    n = 800
    f1 = rng.standard_normal(n)
    f2 = rng.standard_normal(n)
    data = {
        "A": f1 + 0.1 * rng.standard_normal(n),
        "B": f1 + 0.1 * rng.standard_normal(n),
        "C": f1 + 0.1 * rng.standard_normal(n),
        "D": f2 + 0.1 * rng.standard_normal(n),
        "E": f2 + 0.1 * rng.standard_normal(n),
    }
    return pd.DataFrame(data).corr()


def test_quasi_diag_is_permutation():
    corr = _block_corr()
    second = euclidean_distance(correlation_distance(corr))
    link = tree_linkage(second, method="single")
    order = get_quasi_diag(link)
    assert sorted(order) == list(range(corr.shape[0]))


def test_quasi_diag_reads_leaves_left_to_right():
    # Merges: (1, 3) -> 4, (0, 4) -> 5, (2, 5) -> root.
    link = np.array([[1, 3, 0.1, 2], [0, 4, 0.2, 3], [2, 5, 0.3, 4]], dtype=float)
    assert get_quasi_diag(link) == [2, 0, 1, 3]


def test_quasi_diag_order_returns_labels():
    corr = _block_corr()
    second = euclidean_distance(correlation_distance(corr))
    labels = quasi_diag_order(second, method="single")
    assert sorted(labels) == sorted(corr.index.tolist())


def test_quasi_diag_keeps_blocks_contiguous():
    corr = _block_corr()
    second = euclidean_distance(correlation_distance(corr))
    labels = quasi_diag_order(second, method="single")
    block1 = {"A", "B", "C"}
    positions = [i for i, lab in enumerate(labels) if lab in block1]
    # Members of a tight block should occupy consecutive positions.
    assert positions == list(range(min(positions), max(positions) + 1))


def test_tree_linkage_rejects_unknown_method():
    corr = _block_corr()
    second = euclidean_distance(correlation_distance(corr))
    try:
        tree_linkage(second, method="not-a-method")
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected ValueError for unknown method")
