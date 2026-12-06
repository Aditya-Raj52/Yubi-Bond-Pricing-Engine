from datetime import date
from src.schedule import BDC, Calendar, add_months, notional_schedule


def test_eom_schedule_feb():
    s = notional_schedule(date(2023, 8, 31), date(2025, 2, 28), 2, eom=True)
    assert s == [date(2023, 8, 31), date(2024, 2, 29), date(2024, 8, 31), date(2025, 2, 28)]


def test_non_eom_clamps_day():
    s = notional_schedule(date(2023, 12, 1), date(2025, 3, 30), 12, eom=False)
    assert date(2025, 2, 28) in s and date(2024, 2, 29) in s


def test_strictly_increasing_and_covers_issue():
    s = notional_schedule(date(2020, 3, 17), date(2031, 1, 5), 4)
    assert all(a < b for a, b in zip(s, s[1:])) and s[0] <= date(2020, 3, 17) and s[-1] == date(2031, 1, 5)


def test_business_day_adjustment():
    sat = date(2024, 6, 29)  # Saturday; Monday Jul 1
    cal = Calendar()
    assert cal.adjust(sat, BDC.FOLLOWING) == date(2024, 7, 1)
    assert cal.adjust(sat, BDC.MOD_FOLLOWING) == date(2024, 6, 28)  # crosses month -> back
    assert cal.adjust(sat, BDC.NONE) == sat


def test_holiday_roll():
    cal = Calendar(frozenset({date(2024, 8, 15)}))  # Thursday holiday
    assert cal.adjust(date(2024, 8, 15), BDC.FOLLOWING) == date(2024, 8, 16)


def test_add_months_year_wrap():
    assert add_months(date(2024, 11, 30), 3) == date(2025, 2, 28)
