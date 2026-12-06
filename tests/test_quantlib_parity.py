"""Oracle test: our prices vs QuantLib (dev-only dependency) on random bonds.

Scope note: QuantLib discounts each period as (1+y/f)^(f*yearfrac) and pays stub coupons as
rate*yearfrac; we use whole coupon periods (street/ICMA convention) and pro-rate rate/f. The two are
identical when every schedule date has day <= 27 (30/360 periods are then exactly 1/f), so parity
is asserted in that regime (regular AND stub schedules, settlement anywhere). Days 28-31 differ by
convention, not by error (see SUBMISSION.md section 7).
"""
import random
from datetime import date, timedelta
from decimal import Decimal as Dec
import pytest

ql = pytest.importorskip("QuantLib")
from src.bond import Bond
from src.daycount import DayCount
from src.pricing import price_ref

DC = {DayCount.THIRTY_360_US: ql.Thirty360(ql.Thirty360.USA),  # NASD rules incl. Feb-EOM (BondBasis has none)
      DayCount.THIRTY_E_360: ql.Thirty360(ql.Thirty360.European)}
FREQ = {1: ql.Annual, 2: ql.Semiannual, 4: ql.Quarterly, 12: ql.Monthly}


def ql_add(d, months):
    from src.schedule import add_months
    return add_months(d, months)


def qd(d): return ql.Date(d.day, d.month, d.year)


@pytest.mark.parametrize("dc", list(DC))
def test_parity_regular_bonds(dc):
    rnd = random.Random(11)
    worst, n, stubs = 0.0, 0, 0
    for _ in range(200):
        f = rnd.choice([1, 2, 4, 12])
        iss = date(2018, 1, 1) + timedelta(days=rnd.randint(0, 2000))
        mat = iss + timedelta(days=rnd.randint(500, 365 * 12))
        if rnd.random() < 0.4:  # also exercise regular (non-stub) schedules: maturity on an exact period multiple
            mat = ql_add(iss, 12 // f * rnd.randint(4, 40))
        mat = mat.replace(day=min(mat.day, 27))
        stl = iss + timedelta(days=rnd.randint(0, (mat - iss).days - 5))
        cpn, y = rnd.uniform(0, 0.12), rnd.uniform(0.01, 0.15)
        b = Bond(iss, mat, Dec(repr(cpn)), f, daycount=dc)
        ours = price_ref(b, stl, Dec(repr(y)))
        # QuantLib: build schedule backward, unadjusted, end-of-month matched to ours
        eom = (mat + timedelta(days=1)).day == 1
        sched = ql.Schedule(qd(iss), qd(mat), ql.Period(FREQ[f]), ql.NullCalendar(), ql.Unadjusted, ql.Unadjusted,
                            ql.DateGeneration.Backward, eom)
        bond = ql.FixedRateBond(0, 100.0, sched, [cpn], DC[dc])
        ql.Settings.instance().evaluationDate = qd(stl)
        bond_settle = qd(stl)
        yld = ql.InterestRate(y, DC[dc], ql.Compounded, FREQ[f])
        q_clean = ql.BondFunctions.cleanPrice(bond, yld, bond_settle)
        # NB: no stubs are skipped. QuantLib's Backward schedule always starts at the issue date, so
        # stubs are detected with isRegular(1) (not dates()[0]) and counted below.
        stubs += not sched.isRegular(1)
        worst = max(worst, abs(q_clean - float(ours["clean"])))
        n += 1
    assert n >= 150 and worst < 1e-6, (n, worst)
    assert stubs >= 20 and n - stubs >= 20, (stubs, n)  # both stub and regular schedules really exercised
