"""Price elasticity of demand: eps = d ln Q / d ln P via log-log OLS.

ASSUMPTION (documented in SUBMISSION.md): the brief does not define the data, so we
estimate elasticity of traded quantity w.r.t. clean price from observed (price, qty)
pairs. 95% CI uses a normal approximation (z=1.96).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class Elasticity:
    epsilon: float
    stderr: float
    ci95: tuple
    n: int
    r2: float


def estimate_elasticity(prices, quantities) -> Elasticity:
    p, q = np.asarray(prices, float), np.asarray(quantities, float)
    if p.ndim != 1 or p.shape != q.shape or p.size < 3:
        raise ValueError("need >= 3 matching 1-D (price, quantity) observations")
    if not (np.all(np.isfinite(p)) and np.all(np.isfinite(q))):
        raise ValueError("prices and quantities must be finite")
    if np.any(p <= 0) or np.any(q <= 0):
        raise ValueError("prices and quantities must be positive")
    x, y = np.log(p), np.log(q)
    xc = x - x.mean()
    sxx = float(xc @ xc)
    if sxx == 0:
        raise ValueError("price has no variation")
    b = float(xc @ (y - y.mean()) / sxx)
    a = y.mean() - b * x.mean()
    resid = y - (a + b * x)
    n = p.size
    se = float(np.sqrt(resid @ resid / (n - 2) / sxx))
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - float(resid @ resid) / ss_tot if ss_tot else 1.0
    return Elasticity(b, se, (b - 1.96 * se, b + 1.96 * se), n, r2)
