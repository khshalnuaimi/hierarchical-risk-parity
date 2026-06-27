"""Tests for weight allocation: IVP, cluster variance, and HRP bisection."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hrp.allocation import (
    cluster_var,
    equal_weights,
    hrp_weights,
    inverse_variance_weights,
)


def _toy_cov() -> pd.DataFrame:
    """A 4-asset covariance with two correlated pairs."""
    labels = ["A", "B", "C", "D"]
    cov = np.array(
        [
            [0.10, 0.08, 0.01, 0.00],
            [0.08, 0.12, 0.00, 0.01],
            [0.01, 0.00, 0.20, 0.15],
            [0.00, 0.01, 0.15, 0.25],
        ]
    )
    return pd.DataFrame(cov, index=labels, columns=labels)


def test_ivp_weights_sum_to_one_and_nonnegative():
    cov = _toy_cov()
    w = inverse_variance_weights(cov)
    assert np.isclose(w.sum(), 1.0)
    assert (w >= 0).all()


def test_ivp_weights_known_values():
    # Diagonal covariance -> weights proportional to 1/variance.
    cov = pd.DataFrame(
        np.diag([1.0, 2.0, 4.0]),
        index=["A", "B", "C"],
        columns=["A", "B", "C"],
    )
    w = inverse_variance_weights(cov)
    raw = np.array([1.0, 0.5, 0.25])
    expected = raw / raw.sum()
    assert np.allclose(w.to_numpy(), expected)


def test_cluster_var_matches_manual():
    cov = _toy_cov()
    items = ["A", "B"]
    w = inverse_variance_weights(cov.loc[items, items]).to_numpy()
    expected = float(w @ cov.loc[items, items].to_numpy() @ w)
    assert np.isclose(cluster_var(cov, items), expected)


def test_hrp_weights_sum_to_one_and_nonnegative():
    cov = _toy_cov()
    w = hrp_weights(cov)
    assert np.isclose(w.sum(), 1.0)
    assert (w >= 0).all()
    # Output indexed like the input covariance.
    assert list(w.index) == list(cov.index)


def test_hrp_weights_two_assets_inverse_variance():
    # With two assets HRP reduces to a single inverse-variance split.
    cov = pd.DataFrame(
        [[0.04, 0.0], [0.0, 0.16]],
        index=["X", "Y"],
        columns=["X", "Y"],
    )
    w = hrp_weights(cov)
    # var_x = 0.04, var_y = 0.16 -> alpha = 1 - vx/(vx+vy) = 0.8 to X.
    assert np.isclose(w["X"], 0.8)
    assert np.isclose(w["Y"], 0.2)


def test_hrp_on_larger_random_cov():
    rng = np.random.default_rng(7)
    n = 12
    a = rng.standard_normal((200, n))
    cov = pd.DataFrame(
        np.cov(a, rowvar=False),
        index=[f"S{i}" for i in range(n)],
        columns=[f"S{i}" for i in range(n)],
    )
    w = hrp_weights(cov)
    assert np.isclose(w.sum(), 1.0)
    assert (w >= -1e-12).all()
    assert w.shape[0] == n


def test_equal_weights():
    cov = _toy_cov()
    w = equal_weights(cov)
    assert np.allclose(w.to_numpy(), 0.25)
    assert np.isclose(w.sum(), 1.0)


def test_average_vs_single_linkage_both_valid():
    cov = _toy_cov()
    w_single = hrp_weights(cov, method="single")
    w_avg = hrp_weights(cov, method="average")
    for w in (w_single, w_avg):
        assert np.isclose(w.sum(), 1.0)
        assert (w >= 0).all()


# --- Known-answer reference test (regression lock) ----------------------------


def _block_cov() -> pd.DataFrame:
    """4-asset covariance with a clear 2+2 block structure.

    {A, B} form one tightly correlated, lower-variance block; {C, D} form a
    second, higher-variance block; cross-block covariances are negligible.
    """
    labels = ["A", "B", "C", "D"]
    cov = np.array(
        [
            [0.040, 0.030, 0.002, 0.001],
            [0.030, 0.050, 0.001, 0.002],
            [0.002, 0.001, 0.090, 0.070],
            [0.001, 0.002, 0.070, 0.120],
        ]
    )
    return pd.DataFrame(cov, index=labels, columns=labels)


def test_hrp_known_answer_block_cov():
    """Pin HRP weights on a fixed 2+2 block covariance against regressions.

    The 2+2 block structure (low-variance {A, B}, high-variance {C, D}) makes
    the recursive bisection hand-verifiable: the top split allocates by inverse
    cluster variance, so the low-variance block must take the larger budget.
    The full vector below was derived from the algorithm and the hand check,
    then frozen so any future change to the implementation that alters the
    weights fails this test.
    """
    cov = _block_cov()
    w = hrp_weights(cov)
    expected = pd.Series(
        [0.38793103448275873, 0.3103448275862069, 0.1724137931034482,
         0.12931034482758616],
        index=["A", "B", "C", "D"],
    )
    assert np.allclose(w.to_numpy(), expected.to_numpy(), atol=1e-10)
    assert list(w.index) == ["A", "B", "C", "D"]
    # The lower-variance block {A, B} receives the larger budget.
    assert w["A"] + w["B"] > w["C"] + w["D"]


# --- Edge cases ---------------------------------------------------------------


def test_hrp_single_asset_returns_full_weight():
    cov = pd.DataFrame([[0.04]], index=["A"], columns=["A"])
    w = hrp_weights(cov)
    assert list(w.index) == ["A"]
    assert np.isclose(w["A"], 1.0)


def test_hrp_empty_cov_raises():
    cov = pd.DataFrame(index=pd.Index([], dtype=object))
    with pytest.raises(ValueError, match="at least one asset"):
        hrp_weights(cov)


def test_hrp_duplicate_labels_raise():
    cov = pd.DataFrame(
        np.diag([0.04, 0.09, 0.16]),
        index=["A", "A", "B"],
        columns=["A", "A", "B"],
    )
    with pytest.raises(ValueError, match="duplicate"):
        hrp_weights(cov)


def test_hrp_zero_variance_asset_raises():
    cov = pd.DataFrame(
        np.diag([0.04, 0.0, 0.16]),
        index=["A", "B", "C"],
        columns=["A", "B", "C"],
    )
    with pytest.raises(ValueError, match="strictly positive"):
        hrp_weights(cov)


def test_ivp_zero_variance_asset_raises():
    cov = pd.DataFrame(
        np.diag([0.04, 0.0]),
        index=["A", "B"],
        columns=["A", "B"],
    )
    with pytest.raises(ValueError, match="strictly positive"):
        inverse_variance_weights(cov)


def test_ivp_duplicate_labels_raise():
    cov = pd.DataFrame(
        np.diag([0.04, 0.16]),
        index=["A", "A"],
        columns=["A", "A"],
    )
    with pytest.raises(ValueError, match="duplicate"):
        inverse_variance_weights(cov)


def test_hrp_non_square_cov_raises():
    cov = pd.DataFrame(
        np.zeros((2, 3)),
        index=["A", "B"],
        columns=["A", "B", "C"],
    )
    with pytest.raises(ValueError, match="square"):
        hrp_weights(cov)


def test_hrp_mismatched_labels_raise():
    cov = pd.DataFrame(
        np.diag([0.04, 0.09]),
        index=["A", "B"],
        columns=["X", "Y"],
    )
    with pytest.raises(ValueError, match="labels must match"):
        hrp_weights(cov)
