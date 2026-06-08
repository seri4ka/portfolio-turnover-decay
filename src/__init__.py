"""Utilities for portfolio-turnover experiments under decay operators."""

from .turnover import empirical_turnover, apply_decay, increment_matrix, covariance_turnover_proxy
from .decay_operators import linear_decay, exponential_decay, is_admissible_decay
from .optimization import optimal_admissible_decay, target_turnover_decay
from .synthetic_models import simulate_gaussian_ar1, theoretical_ar1_turnover_linear_decay
