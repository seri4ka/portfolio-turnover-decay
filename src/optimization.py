"""Optimization routines for admissible decay-vector selection."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from .turnover import covariance_turnover_proxy


def _project_psd(a: np.ndarray, eps: float = 0.0) -> np.ndarray:
    """Symmetrize and project a matrix onto the positive semidefinite cone."""
    a = 0.5 * (a + a.T)
    vals, vecs = np.linalg.eigh(a)
    vals = np.maximum(vals, eps)
    return (vecs * vals) @ vecs.T


def optimal_admissible_decay(sigma_delta: np.ndarray, psd_project: bool = True) -> np.ndarray:
    """Solve min d' Sigma d s.t. d >= 0 and sum(d)=1."""
    sigma_delta = np.asarray(sigma_delta, dtype=float)
    if sigma_delta.ndim != 2 or sigma_delta.shape[0] != sigma_delta.shape[1]:
        raise ValueError("sigma_delta must be a square matrix")
    if psd_project:
        sigma_delta = _project_psd(sigma_delta)
    n = sigma_delta.shape[0]
    x0 = np.ones(n) / n
    constraints = ({"type": "eq", "fun": lambda x: np.sum(x) - 1.0},)
    bounds = [(0.0, 1.0)] * n

    def objective(x: np.ndarray) -> float:
        return float(x @ sigma_delta @ x)

    result = minimize(objective, x0=x0, method="SLSQP", bounds=bounds, constraints=constraints,
                      options={"ftol": 1e-12, "maxiter": 2000})
    if not result.success:
        raise RuntimeError(f"SLSQP failed: {result.message}")
    d = np.maximum(result.x, 0.0)
    return d / d.sum()


def target_turnover_decay(sigma_delta: np.ndarray, target_turnover: float) -> np.ndarray:
    """Select least-smoothed admissible vector satisfying a turnover cap.

    This solves min ||d-e0||^2 subject to d in simplex and proxy(d) <= target_turnover.
    """
    sigma_delta = _project_psd(np.asarray(sigma_delta, dtype=float))
    n = sigma_delta.shape[0]
    e0 = np.zeros(n)
    e0[0] = 1.0
    if covariance_turnover_proxy(e0, sigma_delta) <= target_turnover:
        return e0

    constraints = [
        {"type": "eq", "fun": lambda x: np.sum(x) - 1.0},
        {"type": "ineq", "fun": lambda x: target_turnover - covariance_turnover_proxy(x, sigma_delta)},
    ]
    bounds = [(0.0, 1.0)] * n
    x0 = np.ones(n) / n

    def objective(x: np.ndarray) -> float:
        return float(np.sum((x - e0) ** 2))

    result = minimize(objective, x0=x0, method="SLSQP", bounds=bounds, constraints=constraints,
                      options={"ftol": 1e-12, "maxiter": 2000})
    if not result.success:
        raise RuntimeError(f"target-turnover optimization failed: {result.message}")
    d = np.maximum(result.x, 0.0)
    return d / d.sum()
