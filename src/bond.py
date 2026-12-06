"""Bond term sheet and cash-flow construction (shared by all pricing paths)."""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, localcontext
from fractions import Fraction

from .daycount import DayCount, year_fraction
from .schedule import BDC, Calendar, notional_schedule

PREC = 50  # Decimal precision for every monetary computation


@dataclass(frozen=True)
class Bond:
    issue_date: date
    maturity_date: date
    coupon_rate: Decimal          # annual, e.g. Decimal("0.0825")
    freq: int = 2                 # coupons per year (also compounding frequency)
    face: Decimal = Decimal(100)
    daycount: DayCount = DayCount.THIRTY_360_US
    bdc: BDC = BDC.NONE
    calendar: Calendar = field(default_factory=Calendar)
    eom: bool = True


@dataclass(frozen=True)
class CashFlows:
    """Cash flows after settlement. exponents[i] = discount periods (w + i)."""
    pay_dates: list            # business-day-adjusted payment dates
    amounts: list              # Decimal
    exponents: list            # Fraction, in coupon periods
    accrued: Decimal
    freq: int
    face: Decimal


def _ratio(num: Fraction, den: Fraction) -> Fraction:
    """num/den, defined as 0 for a zero-length period (e.g. 30->31 of a month under 30/360)."""
    return num / den if den != 0 else Fraction(0)


def build_cashflows(bond: Bond, settle: date) -> CashFlows:
    with localcontext() as ctx:
        ctx.prec = PREC
        return _build_cashflows(bond, settle)


def _build_cashflows(bond: Bond, settle: date) -> CashFlows:
    if not (bond.issue_date <= settle < bond.maturity_date):
        raise ValueError("settlement must satisfy issue <= settle < maturity")
    if not (bond.face.is_finite() and bond.face > 0):
        raise ValueError("face must be a finite number > 0")
    if not (bond.coupon_rate.is_finite() and bond.coupon_rate >= 0):
        raise ValueError("coupon_rate must be finite and >= 0")
    sched = notional_schedule(bond.issue_date, bond.maturity_date, bond.freq, bond.eom)
    n = len(sched) - 1
    # k = first period whose end is strictly after settlement
    k = next(i for i in range(1, n + 1) if sched[i] > settle)
    base = bond.face * bond.coupon_rate / bond.freq

    def coupon(i: int) -> Decimal:
        start, end = sched[i - 1], sched[i]
        if start < bond.issue_date:  # first-period stub: pro-rate from issue
            ratio = _ratio(year_fraction(bond.issue_date, end, bond.daycount), year_fraction(start, end, bond.daycount))
            return base * Decimal(ratio.numerator) / Decimal(ratio.denominator)
        return base

    full = year_fraction(sched[k - 1], sched[k], bond.daycount)
    acc_frac = _ratio(year_fraction(sched[k - 1], settle, bond.daycount), full) if settle > sched[k - 1] else Fraction(0)
    w = 1 - acc_frac
    # Accrued: coupon of the current period times elapsed fraction of the (possibly stub) period
    cur_start = max(sched[k - 1], bond.issue_date)
    cur_len = year_fraction(cur_start, sched[k], bond.daycount)
    cur_el = year_fraction(cur_start, settle, bond.daycount) if settle > cur_start else Fraction(0)
    acc_ratio = _ratio(cur_el, cur_len)
    accrued = coupon(k) * Decimal(acc_ratio.numerator) / Decimal(acc_ratio.denominator)

    pay, amt, exp = [], [], []
    for i in range(k, n + 1):
        cf = coupon(i) + (bond.face if i == n else Decimal(0))
        adj = bond.calendar.adjust(sched[i], bond.bdc)
        if adj <= settle:
            # Business-day roll moved an unpaid coupon to/before settlement (modified-following rolls
            # backward). Cum/ex-coupon treatment is ambiguous, so reject instead of guessing.
            raise ValueError(f"adjusted payment date {adj} is on/before settlement {settle}; unsupported")
        pay.append(adj)
        amt.append(cf)
        exp.append(w + (i - k))
    return CashFlows(pay, amt, exp, accrued, bond.freq, bond.face)
