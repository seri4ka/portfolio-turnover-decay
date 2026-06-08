"""Turnover and covariance-proxy calculations."""
from __future__ import annotations

import numpy as np


def empirical_turnover(w: np.ndarray) -> float:
    """Compute sample one-period absolute turnover for a weight series."""
    w = np.asarray(w, dtype=float)
    if w.ndim != 1:
        raise ValueError("w must be a one-dimensional series")
    if len(w) < 2:
        raise ValueError("w must contain at least two observations")
    return float(np.mean(np.abs(np.diff(w))))


def apply_decay(w: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Apply an admissible finite-lag decay vector to a weight series.

    The returned series has length len(w)-len(d)+1 and corresponds to
    w^d_t = sum_i d_i w_{t-i}, with d_0 on the most recent observation.
    """
    w = np.asarray(w, dtype=float)
    d = np.asarray(d, dtype=float)
    if w.ndim != 1 or d.ndim != 1:
        raise ValueError("w and d must be one-dimensional")
    if len(d) > len(w):
        raise ValueError("decay length cannot exceed series length")
    # Sliding windows in chronological order; reverse d because d_0 is most recent.
    windows = np.lib.stride_tricks.sliding_window_view(w, len(d))
    return windows @ d[::-1]


def increment_matrix(w: np.ndarray, n: int) -> np.ndarray:
    """Construct the matrix of recent increments used for Sigma_Delta.

    Rows are (Delta w_t, Delta w_{t-1}, ..., Delta w_{t-n+1}).
    """
    if n <= 0:
        raise ValueError("n must be positive")
    w = np.asarray(w, dtype=float)
    dw = np.diff(w)
    if len(dw) < n:
        raise ValueError("series is too short for this decay length")
    windows = np.lib.stride_tricks.sliding_window_view(dw, n)
    return windows[:, ::-1]


def increment_covariance(w: np.ndarray, n: int, demean: bool = True) -> np.ndarray:
    """Estimate the covariance matrix of recent increments."""
    x = increment_matrix(w, n)
    if demean:
        x = x - x.mean(axis=0, keepdims=True)
    return (x.T @ x) / len(x)


def covariance_turnover_proxy(d: np.ndarray, sigma_delta: np.ndarray) -> float:
    """Gaussian covariance-based turnover proxy sqrt(2/pi)*sqrt(d' Sigma d)."""
    d = np.asarray(d, dtype=float)
    sigma_delta = np.asarray(sigma_delta, dtype=float)
    q = float(d @ sigma_delta @ d)
    q = max(q, 0.0)
    return float(np.sqrt(2.0 / np.pi) * np.sqrt(q))
