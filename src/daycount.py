"""Day-count conventions. All fractions are exact `Fraction`s (no float error)."""
from __future__ import annotations
import calendar
from datetime import date
from enum import Enum
from fractions import Fraction


class DayCount(str, Enum):
    THIRTY_360_US = "30/360US"
    THIRTY_E_360 = "30E/360"
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT-ISDA"


def _is_last_feb(d: date) -> bool:
    return d.month == 2 and d.day == calendar.monthrange(d.year, 2)[1]


def _days_30_360_us(d1: date, d2: date) -> int:
    """NASD / Bond-basis 30/360 incl. February end-of-month rules."""
    y1, m1, dd1 = d1.year, d1.month, d1.day
    y2, m2, dd2 = d2.year, d2.month, d2.day
    if _is_last_feb(d1) and _is_last_feb(d2):
        dd2 = 30
    if _is_last_feb(d1):
        dd1 = 30
    if dd2 == 31 and dd1 >= 30:
        dd2 = 30
    if dd1 == 31:
        dd1 = 30
    return 360 * (y2 - y1) + 30 * (m2 - m1) + (dd2 - dd1)


def _days_30e_360(d1: date, d2: date) -> int:
    dd1, dd2 = min(d1.day, 30), min(d2.day, 30)
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)


def _act_act_isda(d1: date, d2: date) -> Fraction:
    if d1 == d2:
        return Fraction(0)
    if d1 > d2:
        return -_act_act_isda(d2, d1)
    total = Fraction(0)
    for y in range(d1.year, d2.year + 1):
        start = max(d1, date(y, 1, 1))
        end = min(d2, date(y + 1, 1, 1))
        if end > start:
            total += Fraction((end - start).days, 366 if calendar.isleap(y) else 365)
    return total


def year_fraction(d1: date, d2: date, dc: DayCount) -> Fraction:
    """Exact year fraction between d1 and d2 under convention `dc`."""
    if dc is DayCount.THIRTY_360_US:
        return Fraction(_days_30_360_us(d1, d2), 360)
    if dc is DayCount.THIRTY_E_360:
        return Fraction(_days_30e_360(d1, d2), 360)
    if dc is DayCount.ACT_360:
        return Fraction((d2 - d1).days, 360)
    if dc is DayCount.ACT_365F:
        return Fraction((d2 - d1).days, 365)
    if dc is DayCount.ACT_ACT_ISDA:
        return _act_act_isda(d1, d2)
    raise ValueError(f"unsupported day count: {dc}")
