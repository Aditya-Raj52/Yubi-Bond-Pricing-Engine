"""Reference (exact Decimal) pricer + vectorised NumPy batch pricer."""
from __future__ import annotations
from datetime import date
from decimal import Decimal, localcontext
import numpy as np

from .bond import PREC, Bond, CashFlows, build_cashflows


def _dec(fr) -> Decimal:
    return Decimal(fr.numerator) / Decimal(fr.denominator)


def dirty_price_ref(cf: CashFlows, y: Decimal) -> Decimal:
    """P = sum CF_i / (1 + y/f)^(w+i), evaluated in 50-digit Decimal."""
    with localcontext() as ctx:
        ctx.prec = PREC
        y = Decimal(y)
        if not y.is_finite():
            raise ValueError("yield must be finite")
        base = 1 + y / cf.freq
        if base <= 0:
            raise ValueError("yield must be > -freq")
        return sum((a * base ** (-_dec(e)) for a, e in zip(cf.amounts, cf.exponents)), Decimal(0))


def price_ref(bond: Bond, settle: date, y: Decimal) -> dict:
    cf = build_cashflows(bond, settle)
    dirty = dirty_price_ref(cf, y)
    return {"dirty": dirty, "clean": dirty - cf.accrued, "accrued": cf.accrued}


# ---------- vectorised path ----------
class Batch:
    """Flattened cash flows of many bonds (CSR-style) for NumPy pricing."""

    def __init__(self, cfs: list[CashFlows]):
        self.n = len(cfs)
        lens = [len(c.amounts) for c in cfs]
        self.off = np.concatenate(([0], np.cumsum(lens)))  # CSR offsets: bond i = [off[i], off[i+1])
        self.idx = np.repeat(np.arange(self.n), lens)
        self.amt = np.array([float(a) for c in cfs for a in c.amounts])
        self.exp = np.array([float(e) for c in cfs for e in c.exponents])
        self.freq = np.array([c.freq for c in cfs], dtype=float)
        self.accrued = np.array([float(c.accrued) for c in cfs])

    def _log_base(self, y) -> np.ndarray:
        y = np.asarray(y, dtype=float)
        if y.shape != (self.n,):
            raise ValueError("need exactly one yield per bond")
        if not np.all(np.isfinite(y)):
            raise ValueError("yield must be finite")
        if not np.all(1.0 + y / self.freq > 0):
            raise ValueError("yield must be > -freq")
        return np.log1p(y / self.freq)

    def dirty(self, y: np.ndarray) -> np.ndarray:
        lb = self._log_base(y)
        return np.bincount(self.idx, weights=self.amt * np.exp(-self.exp * lb[self.idx]), minlength=self.n)

    def clean(self, y):
        return self.dirty(y) - self.accrued

    def risk(self, y: np.ndarray) -> dict:
        """Macaulay/modified duration (years), convexity (years^2) and DV01.

        DV01 = modified duration * dirty price * 1e-4, i.e. the price change per 1bp in the
        same currency units as the bond's own face (NOT normalised to 100 face).
        """
        lb = self._log_base(y)
        f = self.freq
        base = np.exp(lb)
        t = self.exp
        pv = self.amt * np.exp(-t * lb[self.idx])
        dirty = np.bincount(self.idx, weights=pv, minlength=self.n)
        if not np.all(dirty > 0):
            raise ValueError("dirty price must be positive to compute risk")
        mac_p = np.bincount(self.idx, weights=pv * t, minlength=self.n) / dirty
        mac = mac_p / f
        mod = mac / base
        conv_p = np.bincount(self.idx, weights=pv * t * (t + 1), minlength=self.n) / dirty
        conv = conv_p / (f * f * base * base)
        return {"macaulay": mac, "modified": mod, "convexity": conv, "dv01": mod * dirty * 1e-4}
