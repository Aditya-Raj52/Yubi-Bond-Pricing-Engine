"""Yield solver: safeguarded Newton (bisection fallback) on a monotone price curve."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from .pricing import Batch


@dataclass
class SolveResult:
    yield_: float
    iterations: int
    converged: bool


def solve_yield(batch: Batch, i: int, target_dirty: float, tol: float = 1e-13, max_iter: int = 200) -> SolveResult:
    """Solve dirty(y) = target for bond i.

    Price is continuous and strictly decreasing on y in (-freq, inf), going to +inf as y -> -freq
    and to 0 as y -> inf. So a bracket exists for every finite target > 0 (it can be very close to
    -freq for huge prices); bracket expansion below reports the remaining unattainable cases.
    """
    sl = slice(batch.off[i], batch.off[i + 1])
    amt, e, f = batch.amt[sl], batch.exp[sl], batch.freq[i]
    if not (np.isfinite(target_dirty) and target_dirty > 0):
        raise ValueError("price must be positive")

    def p(y):
        with np.errstate(all="ignore"):
            return float(np.sum(amt * np.exp(-e * np.log1p(y / f))))

    def dp(y):
        return float(np.sum(-amt * e / f * np.exp(-(e + 1) * np.log1p(y / f))))

    lo, hi = -f + 1e-9, 1.0
    if p(lo) < target_dirty:
        raise ValueError("price unattainable (above max price for y > -freq)")
    while p(hi) > target_dirty:
        hi *= 2
        if hi > 1e6:
            raise ValueError("price unattainable (too low)")
    y = min(max(0.05, lo + 1e-6), hi)
    for it in range(1, max_iter + 1):
        r = p(y) - target_dirty
        if abs(r) < tol * max(1.0, target_dirty):
            return SolveResult(y, it, True)
        if r > 0:
            lo = y
        else:
            hi = y
        d = dp(y)
        step = y - r / d if d != 0 else None
        y = step if step is not None and lo < step < hi else 0.5 * (lo + hi)
        if hi - lo <= 4 * np.finfo(float).eps * max(1.0, abs(y)):  # a few ULPs at |y|
            return SolveResult(y, it, True)
    return SolveResult(y, max_iter, False)
