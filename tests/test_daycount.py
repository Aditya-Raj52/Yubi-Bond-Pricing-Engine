from datetime import date
from fractions import Fraction
import pytest
from src.daycount import DayCount as D, year_fraction as yf


def test_30_360_us_known_values():
    assert yf(date(2024, 1, 31), date(2024, 3, 31), D.THIRTY_360_US) == Fraction(60, 360)
    assert yf(date(2024, 2, 29), date(2025, 2, 28), D.THIRTY_360_US) == Fraction(1)  # both last-Feb -> 30
    assert yf(date(2024, 1, 30), date(2024, 3, 31), D.THIRTY_360_US) == Fraction(60, 360)


def test_30e_differs_from_us():
    # d1=29th, d2=31st: US keeps 31, European clamps to 30
    assert yf(date(2024, 1, 29), date(2024, 3, 31), D.THIRTY_360_US) == Fraction(62, 360)
    assert yf(date(2024, 1, 29), date(2024, 3, 31), D.THIRTY_E_360) == Fraction(61, 360)


def test_act_conventions():
    assert yf(date(2024, 1, 1), date(2025, 1, 1), D.ACT_360) == Fraction(366, 360)
    assert yf(date(2024, 1, 1), date(2025, 1, 1), D.ACT_365F) == Fraction(366, 365)


def test_act_act_isda_leap_split_is_exact():
    # 2023-07-01 -> 2024-07-01: 184 days in 2023 (/365) + 182 days in 2024 (/366)
    assert yf(date(2023, 7, 1), date(2024, 7, 1), D.ACT_ACT_ISDA) == Fraction(184, 365) + Fraction(182, 366)
    assert yf(date(2024, 1, 1), date(2025, 1, 1), D.ACT_ACT_ISDA) == 1


@pytest.mark.parametrize("dc", list(D))
def test_additivity_act_family(dc):
    if dc in (D.ACT_360, D.ACT_365F, D.ACT_ACT_ISDA):
        a, b, c = date(2023, 5, 3), date(2024, 2, 29), date(2026, 11, 30)
        assert yf(a, b, dc) + yf(b, c, dc) == yf(a, c, dc)
