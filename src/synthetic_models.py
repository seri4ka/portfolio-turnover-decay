"""Synthetic stochastic-process generators and theoretical formulas."""
from __future__ import annotations

import numpy as np


def simulate_gaussian_ar1(phi: float, length: int, sigma_uncond: float = 1.0, seed: int | None = None) -> np.ndarray:
    """Simulate a stationary Gaussian AR(1) process with given unconditional sigma."""
    if not (-1 < phi < 1):
        raise ValueError("phi must be in (-1, 1)")
    if length <= 1:
        raise ValueError("length must be greater than one")
    rng = np.random.default_rng(seed)
    sigma_a = sigma_uncond * np.sqrt(1.0 - phi**2)
    w = np.empty(length, dtype=float)
    w[0] = rng.normal(0.0, sigma_uncond)
    eps = rng.normal(0.0, sigma_a, size=length - 1)
    for t in range(1, length):
        w[t] = phi * w[t - 1] + eps[t - 1]
    return w


def simulate_ar1_with_innovations(phi: float, innovations: np.ndarray, sigma_uncond: float = 1.0) -> np.ndarray:
    """Simulate AR(1) given standardized innovations, scaled to target variance approximately."""
    if not (-1 < phi < 1):
        raise ValueError("phi must be in (-1, 1)")
    innovations = np.asarray(innovations, dtype=float)
    innovations = (innovations - innovations.mean()) / innovations.std(ddof=0)
    sigma_a = sigma_uncond * np.sqrt(1.0 - phi**2)
    w = np.empty(len(innovations) + 1, dtype=float)
    w[0] = 0.0
    for t, eps in enumerate(innovations, start=1):
        w[t] = phi * w[t - 1] + sigma_a * eps
    return w


def theoretical_ar1_turnover_linear_decay(phi: float, n: int, sigma_uncond: float = 1.0) -> float:
    """Closed-form turnover for LD_n applied to stationary Gaussian AR(1)."""
    if n <= 0:
        raise ValueError("n must be positive")
    return float(2.0 * sigma_uncond / (n * np.sqrt(np.pi)) * np.sqrt(1.0 - phi**n))
