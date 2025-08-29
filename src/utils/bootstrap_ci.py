from __future__ import annotations
import numpy as np
from typing import Callable, Optional, Tuple
from scipy.stats import norm

__all__ = ["bootstrap_ci"]

def _nanless(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=float).ravel()
    return a[~np.isnan(a)]

def bootstrap_ci(
    x,
    y=None,
    stat: Callable[[np.ndarray], float] = np.mean,
    n: int = 10_000,
    bca: bool = True,
    alpha: float = 0.05,
    random_state: Optional[int] = None,
) -> Tuple[float, float]:
    """Bootstrap confidence interval for a statistic or difference."""
    if not (0 < alpha < 1):
        raise ValueError("alpha must be in (0, 1)")

    x = _nanless(np.asarray(x))
    if x.size == 0:
        raise ValueError("x must contain at least one non-NaN value")

    if y is not None:
        y = _nanless(np.asarray(y))
        if y.size == 0:
            raise ValueError("y must contain at least one non-NaN value if provided")

    def theta(x_s: np.ndarray, y_s: Optional[np.ndarray]) -> float:
        if y_s is None:
            return float(stat(x_s))
        return float(stat(x_s) - stat(y_s))

    theta_hat = theta(x, y)

    rng = np.random.default_rng(random_state)
    bstats = np.empty(n, dtype=float)

    if y is None:
        nx = x.size
        for i in range(n):
            idx_x = rng.integers(0, nx, size=nx)
            bstats[i] = theta(x[idx_x], None)
    else:
        nx, ny = x.size, y.size
        for i in range(n):
            idx_x = rng.integers(0, nx, size=nx)
            idx_y = rng.integers(0, ny, size=ny)
            bstats[i] = theta(x[idx_x], y[idx_y])

    # Percentile CI baseline
    p_low = np.quantile(bstats, alpha / 2)
    p_high = np.quantile(bstats, 1 - alpha / 2)
    if not bca:
        return float(p_low), float(p_high)

    # BCa components
    prop_less = np.mean(bstats < theta_hat)
    eps = 1.0 / (n * 2.0)
    prop_less = np.clip(prop_less, eps, 1 - eps)
    z0 = norm.ppf(prop_less)

    # Jackknife acceleration
    jack_vals = []
    if x.size > 1:
        for i in range(x.size):
            jack_x = np.delete(x, i)
            jack_vals.append(theta(jack_x, y))
    if y is not None and y.size > 1:
        for j in range(y.size):
            jack_y = np.delete(y, j)
            jack_vals.append(theta(x, jack_y))

    jack_vals = np.asarray(jack_vals, dtype=float)
    if jack_vals.size < 2 or np.allclose(jack_vals, jack_vals[0]):
        return float(p_low), float(p_high)

    jack_mean = np.mean(jack_vals)
    num = np.sum((jack_mean - jack_vals) ** 3)
    den = 6.0 * (np.sum((jack_mean - jack_vals) ** 2) ** 1.5)
    if den == 0 or not np.isfinite(num / den):
        return float(p_low), float(p_high)

    a = num / den

    def adj(alpha_scalar: float) -> float:
        z_alpha = norm.ppf(alpha_scalar)
        num2 = z0 + z_alpha
        denom2 = 1 - a * num2
        return float(norm.cdf(z0 + num2 / denom2))

    a1 = np.clip(adj(alpha / 2), 0.0, 1.0)
    a2 = np.clip(adj(1 - alpha / 2), 0.0, 1.0)

    bca_low = np.quantile(bstats, a1)
    bca_high = np.quantile(bstats, a2)
    low = float(min(bca_low, bca_high))
    high = float(max(bca_low, bca_high))
    return low, high
