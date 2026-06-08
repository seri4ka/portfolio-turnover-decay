"""Decay-vector construction utilities."""
from __future__ import annotations

import numpy as np


def is_admissible_decay(d: np.ndarray, tol: float = 1e-10) -> bool:
    """Return True if d is nonnegative and sums to one."""
    d = np.asarray(d, dtype=float)
    return d.ndim == 1 and np.all(d >= -tol) and abs(float(d.sum()) - 1.0) <= tol


def linear_decay(n: int) -> np.ndarray:
    """Return the length-n linear decay vector (simple moving average)."""
    if n <= 0:
        raise ValueError("n must be positive")
    return np.ones(n, dtype=float) / n


def exponential_decay(n: int, half_life: float) -> np.ndarray:
    """Return a normalized exponentially decaying vector over n lags.

    The first component corresponds to the current weight. A smaller half-life
    puts more mass on recent observations.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if half_life <= 0:
        raise ValueError("half_life must be positive")
    lags = np.arange(n, dtype=float)
    weights = 0.5 ** (lags / half_life)
    return weights / weights.sum()
