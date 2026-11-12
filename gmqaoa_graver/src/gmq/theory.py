"""Fairness measures and the unequal-probability coupon collector."""
from __future__ import annotations

import numpy as np
from scipy.integrate import quad


def coupon_collector(p: np.ndarray) -> float:
    """Expected draws until every class i (probability p_i per draw, sum <= 1) has appeared:
    integral over t of 1 - prod_i (1 - exp(-p_i t))."""
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    if len(p) == 0:
        return float("nan")
    vals, cnt = np.unique(p, return_counts=True)
    scale = 1 / vals.min()

    def integrand(u):                 # t = scale * u
        return 1 - np.exp((cnt * np.log1p(-np.exp(-vals * scale * u))).sum())

    hi = np.log(len(p)) + 40
    val, _ = quad(integrand, 0, hi, limit=400, points=[1e-6, 1e-3, 1.0])
    return float(scale * val)


def phi_exact(probs: np.ndarray) -> tuple[float, float]:
    """(N_eff, phi = N_eff / n) of a distribution over n outcomes (normalized here)."""
    p = np.asarray(probs, dtype=float)
    p = p / p.sum()
    neff = 1 / (p**2).sum()
    return float(neff), float(neff / len(p))


def tvd(probs: np.ndarray, fair: np.ndarray) -> float:
    p = np.asarray(probs, dtype=float)
    f = np.asarray(fair, dtype=float)
    return float(0.5 * np.abs(p / p.sum() - f / f.sum()).sum())


def phi_collision(counts: np.ndarray) -> tuple[float, float]:
    """Sampled (N_eff, phi) from outcome counts (zeros included for unseen outcomes), using the
    unbiased collision estimator sum c_i (c_i - 1) / (S (S - 1)) of sum p_i^2."""
    c = np.asarray(counts, dtype=float)
    S = c.sum()
    if S < 2:
        return float("nan"), float("nan")
    coll = (c * (c - 1)).sum() / (S * (S - 1))
    if coll <= 0:
        return float("inf"), float("inf")
    return float(1 / coll), float(1 / coll / len(c))


def tvd_plugin(counts: np.ndarray, fair: np.ndarray) -> float:
    """Plug-in TVD from counts. Biased upward at small samples; reported as a sampled estimate."""
    c = np.asarray(counts, dtype=float)
    return tvd(c, fair) if c.sum() > 0 else float("nan")
