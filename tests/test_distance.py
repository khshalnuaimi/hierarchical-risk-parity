"""Tests for the distance metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from hrp.distance import correlation_distance, euclidean_distance


def _sample_corr() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    x = rng.standard_normal((500, 4))
    # Inject some correlation structure.
    x[:, 1] += 0.8 * x[:, 0]
    x[:, 3] -= 0.5 * x[:, 2]
    df = pd.DataFrame(x, columns=["A", "B", "C", "D"])
    return df.corr()


def test_correlation_distance_zero_diagonal():
    corr = _sample_corr()
    dist = correlation_distance(corr)
    assert np.allclose(np.diag(dist.to_numpy()), 0.0)


def test_correlation_distance_symmetric():
    corr = _sample_corr()
    dist = correlation_distance(corr)
    assert np.allclose(dist.to_numpy(), dist.to_numpy().T)


def test_correlation_distance_range():
    corr = _sample_corr()
    dist = correlation_distance(corr).to_numpy()
    assert dist.min() >= 0.0
    assert dist.max() <= 1.0 + 1e-12


def test_correlation_distance_known_values():
    # rho = 1 -> 0, rho = -1 -> 1, rho = 0 -> sqrt(0.5)
    corr = pd.DataFrame(
        [[1.0, -1.0, 0.0], [-1.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        index=["A", "B", "C"],
        columns=["A", "B", "C"],
    )
    dist = correlation_distance(corr)
    assert dist.loc["A", "B"] == 1.0
    assert dist.loc["A", "A"] == 0.0
    assert np.isclose(dist.loc["A", "C"], np.sqrt(0.5))


def test_correlation_distance_handles_out_of_range_input():
    # Floating-point correlations can stray just outside [-1, 1]; the result
    # must stay finite, with an exactly-zero diagonal regardless of a noisy
    # input diagonal.
    corr = pd.DataFrame(
        [[1.0 + 1e-9, 1.0 + 1e-12, -1.0 - 1e-9],
         [1.0 + 1e-12, 1.0, 0.0],
         [-1.0 - 1e-9, 0.0, 1.0 - 1e-12]],
        index=["A", "B", "C"],
        columns=["A", "B", "C"],
    )
    dist = correlation_distance(corr)
    arr = dist.to_numpy()
    assert np.isfinite(arr).all()
    assert np.allclose(np.diag(arr), 0.0)
    assert arr.min() >= 0.0
    # rho clipped to -1 maps to distance exactly 1.
    assert np.isclose(dist.loc["A", "C"], 1.0)


def test_euclidean_distance_symmetric_zero_diagonal():
    corr = _sample_corr()
    second = euclidean_distance(correlation_distance(corr))
    arr = second.to_numpy()
    assert np.allclose(arr, arr.T)
    assert np.allclose(np.diag(arr), 0.0)
    assert arr.min() >= 0.0


def test_euclidean_distance_matches_bruteforce():
    corr = _sample_corr()
    dist = correlation_distance(corr)
    second = euclidean_distance(dist).to_numpy()
    d = dist.to_numpy()
    n = d.shape[0]
    brute = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            brute[i, j] = np.sqrt(np.sum((d[:, i] - d[:, j]) ** 2))
    assert np.allclose(second, brute, atol=1e-10)
