"""Coupon schedule generation (backward from maturity) with calendars and BDC."""
from __future__ import annotations
import calendar as _cal
from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import Enum


class BDC(str, Enum):
    NONE = "none"
    FOLLOWING = "following"
    MOD_FOLLOWING = "modified_following"


@dataclass(frozen=True)
class Calendar:
    """Weekends + user-supplied holidays. Holidays are data, not hardcoded logic."""
    holidays: frozenset = field(default_factory=frozenset)

    def is_business_day(self, d: date) -> bool:
        return d.weekday() < 5 and d not in self.holidays

    def adjust(self, d: date, bdc: BDC) -> date:
        if bdc is BDC.NONE or self.is_business_day(d):
            return d
        fwd = d
        while not self.is_business_day(fwd):
            fwd += timedelta(days=1)
        if bdc is BDC.FOLLOWING or fwd.month == d.month:
            return fwd
        back = d  # modified following: roll back if forward crosses month end
        while not self.is_business_day(back):
            back -= timedelta(days=1)
        return back


def _month_end(y: int, m: int) -> int:
    return _cal.monthrange(y, m)[1]


def add_months(d: date, n: int, eom: bool = False, anchor_day: int | None = None) -> date:
    idx = d.year * 12 + (d.month - 1) + n
    y, m = divmod(idx, 12)
    m += 1
    last = _month_end(y, m)
    day = last if eom else min(anchor_day or d.day, last)
    return date(y, m, day)


def notional_schedule(issue: date, maturity: date, freq: int, eom: bool = True) -> list[date]:
    """Unadjusted period boundaries d0 < d1 < ... < dn = maturity.

    Built backward from maturity; d0 is the last regular date on/before issue
    (a notional start when the first period is a stub).
    """
    if freq not in (1, 2, 4, 12):
        raise ValueError("freq must be one of 1, 2, 4, 12")
    if maturity <= issue:
        raise ValueError("maturity must be after issue")
    step = 12 // freq
    eom_flag = eom and maturity.day == _month_end(maturity.year, maturity.month)
    dates = [maturity]
    k = 1
    while dates[-1] > issue:
        dates.append(add_months(maturity, -step * k, eom=eom_flag, anchor_day=maturity.day))
        k += 1
    return dates[::-1]
