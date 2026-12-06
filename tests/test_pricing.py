from datetime import date
from decimal import Decimal as Dec
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from src.bond import Bond, build_cashflows
from src.daycount import DayCount
from src.elasticity import estimate_elasticity
from src.pricing import Batch, price_ref
from src.solver import solve_yield

B = Bond(date(2024, 1, 15), date(2029, 1, 15), Dec("0.08"), 2, daycount=DayCount.THIRTY_360_US)


def test_par_on_coupon_date_when_yield_equals_coupon():
    r = price_ref(B, date(2025, 7, 15), Dec("0.08"))
    assert abs(r["clean"] - 100) < Dec("1e-30") and r["accrued"] == 0


def test_accrued_midperiod_30_360():
    r = price_ref(B, date(2025, 4, 15), Dec("0.08"))  # 90/180 of a 4.0 coupon
    assert r["accrued"] == Dec(2)


def test_zero_coupon():
    z = Bond(date(2024, 1, 1), date(2029, 1, 1), Dec(0), 2)
    r = price_ref(z, date(2024, 1, 1), Dec("0.06"))
    assert abs(r["clean"] - 100 / Dec("1.03") ** 10) < Dec("1e-9")
    assert r["accrued"] == 0


def test_settle_on_coupon_date_has_no_accrual_and_excludes_that_coupon():
    cf = build_cashflows(B, date(2025, 7, 15))
    assert cf.accrued == 0 and cf.pay_dates[0] == date(2026, 1, 15)


def test_settle_one_day_before_maturity():
    cf = build_cashflows(B, date(2029, 1, 14))
    assert len(cf.amounts) == 1 and cf.amounts[0] == Dec(104)


@pytest.mark.parametrize("bad", [date(2029, 1, 15), date(2023, 12, 31)])
def test_invalid_settlement(bad):
    with pytest.raises(ValueError):
        build_cashflows(B, bad)


def test_stub_first_coupon_prorated():
    b = Bond(date(2024, 3, 15), date(2026, 1, 15), Dec("0.08"), 2)
    cf = build_cashflows(b, date(2024, 3, 15))
    assert Dec(0) < cf.amounts[0] < Dec(4)


def test_negative_and_extreme_yields_are_finite():
    cf = Batch([build_cashflows(B, date(2025, 4, 15))])
    for y in (-0.05, 0.0, 1.0, 5.0):
        assert np.isfinite(cf.dirty(np.array([y]))[0])
    with pytest.raises(ValueError):
        cf.dirty(np.array([-2.0]))


@st.composite
def bonds(draw):
    iss = date(2015, 1, 1).fromordinal(date(2015, 1, 1).toordinal() + draw(st.integers(0, 3000)))
    mat = iss.fromordinal(iss.toordinal() + draw(st.integers(400, 9000)))
    stl = iss.fromordinal(iss.toordinal() + draw(st.integers(0, (mat - iss).days - 1)))
    b = Bond(iss, mat, Dec(str(draw(st.integers(0, 1400)) / 10000)), draw(st.sampled_from([1, 2, 4, 12])),
             daycount=draw(st.sampled_from(list(DayCount))))
    return b, stl


@settings(max_examples=150, deadline=None)
@given(bonds(), st.floats(0.005, 0.25))
def test_price_monotone_decreasing_in_yield(bs, y):
    b, s = bs
    bt = Batch([build_cashflows(b, s)] * 3)
    p = bt.dirty(np.array([y, y + 0.01, y + 0.02]))
    assert p[0] > p[1] > p[2]


@settings(max_examples=150, deadline=None)
@given(bonds(), st.floats(0.005, 0.25))
def test_yield_round_trip(bs, y):
    b, s = bs
    bt = Batch([build_cashflows(b, s)])
    target = float(bt.dirty(np.array([y]))[0])
    r = solve_yield(bt, 0, target)
    assert r.converged and abs(r.yield_ - y) < 1e-8


@settings(max_examples=100, deadline=None)
@given(bonds(), st.floats(-0.02, 0.3))
def test_vectorised_matches_decimal_reference(bs, y):
    b, s = bs
    cf = build_cashflows(b, s)
    ref = float(price_ref(b, s, Dec(repr(y)))["dirty"])
    assert abs(Batch([cf]).dirty(np.array([y]))[0] - ref) < 1e-9 * max(1, abs(ref))


@settings(max_examples=60, deadline=None)
@given(bonds(), st.floats(0.01, 0.2))
def test_cashflows_strictly_increasing_and_sum(bs, y):
    b, s = bs
    cf = build_cashflows(b, s)
    assert all(a <= c for a, c in zip(cf.pay_dates, cf.pay_dates[1:]))
    e = cf.exponents
    assert all(x < z for x, z in zip(e, e[1:])) and 0 < e[0] <= 1
    assert cf.amounts[-1] >= b.face


def test_risk_matches_finite_difference():
    bt = Batch([build_cashflows(B, date(2025, 4, 15))])
    y, h = 0.07, 1e-5
    p = lambda v: bt.dirty(np.array([v]))[0]
    r = bt.risk(np.array([y]))
    assert abs(r["dv01"][0] - (p(y - h) - p(y + h)) / (2 * h) * 1e-4) < 1e-7
    assert abs(r["convexity"][0] - (p(y + h) - 2 * p(y) + p(y - h)) / h**2 / p(y)) < 1e-3


def test_solver_unattainable_or_invalid_price():
    bt = Batch([build_cashflows(B, date(2025, 4, 15))])
    for bad in (0.0, -5.0, 1e-100):
        with pytest.raises(ValueError):
            solve_yield(bt, 0, bad)


def test_elasticity_recovers_truth():
    rng = np.random.default_rng(1)
    p = rng.uniform(90, 110, 500)
    q = 1e4 * p ** -2.0 * rng.lognormal(0, 0.05, 500)
    e = estimate_elasticity(p, q)
    assert abs(e.epsilon + 2.0) < 4 * e.stderr
    with pytest.raises(ValueError):
        estimate_elasticity([1, 1, 1], [1, 2, 3])


def test_elasticity_ci_coverage_is_near_nominal():
    rng = np.random.default_rng(0)
    hits = 0
    for _ in range(400):
        p = rng.uniform(90, 110, 200)
        q = 1e4 * p ** -1.8 * rng.lognormal(0, 0.1, 200)
        lo, hi = estimate_elasticity(p, q).ci95
        hits += lo <= -1.8 <= hi
    assert 0.91 <= hits / 400 <= 0.99


# ---------------- regression tests from external code review ----------------
def test_zero_length_period_30_31_does_not_divide_by_zero():
    b = Bond(date(2024, 3, 30), date(2025, 3, 31), Dec("0.08"), 12, daycount=DayCount.THIRTY_360_US)
    cf = build_cashflows(b, date(2024, 3, 30))
    assert cf.accrued == 0
    assert cf.amounts[0] == 0  # 30th->31st has a zero 30/360 year-fraction, so a zero stub coupon is correct
    assert all(a > 0 for a in cf.amounts[1:]) and cf.amounts[-1] > b.face


@pytest.mark.parametrize("face", [Dec(0), Dec(-100), Dec("NaN"), Dec("Infinity")])
def test_invalid_face_rejected(face):
    with pytest.raises(ValueError):
        build_cashflows(Bond(date(2024, 1, 15), date(2029, 1, 15), Dec("0.08"), 2, face=face), date(2025, 4, 15))


def test_invalid_coupon_rejected():
    for c in (Dec(-1), Dec("NaN")):
        with pytest.raises(ValueError):
            build_cashflows(Bond(date(2024, 1, 15), date(2029, 1, 15), c, 2), date(2025, 4, 15))


@pytest.mark.parametrize("bad", [-2.0, -3.0, float("nan"), float("inf")])
def test_dirty_and_risk_reject_bad_yields(bad):
    bt = Batch([build_cashflows(B, date(2025, 4, 15))])
    with pytest.raises(ValueError):
        bt.dirty(np.array([bad]))
    with pytest.raises(ValueError):
        bt.risk(np.array([bad]))


def test_reference_rejects_nan_and_inf_yield():
    cf = build_cashflows(B, date(2025, 4, 15))
    from src.pricing import dirty_price_ref
    for bad in (Dec("NaN"), Dec("Infinity"), Dec(-2)):
        with pytest.raises(ValueError):
            dirty_price_ref(cf, bad)


def test_yield_vector_shape_checked():
    bt = Batch([build_cashflows(B, date(2025, 4, 15))])
    with pytest.raises(ValueError):
        bt.dirty(np.array([0.05, 0.06]))


def test_solver_nan_target_rejected_and_high_yield_converges():
    bt = Batch([build_cashflows(B, date(2025, 4, 15))])
    with pytest.raises(ValueError):
        solve_yield(bt, 0, float("nan"))
    target = float(bt.dirty(np.array([12.0]))[0])  # |y| large: ULP > 1e-15, old absolute width check would stall
    r = solve_yield(bt, 0, target)
    assert r.converged and abs(r.yield_ - 12.0) < 1e-8


def test_solver_negative_yield_region():
    bt = Batch([build_cashflows(B, date(2025, 4, 15))])
    y = -0.03  # price above sum of undiscounted CFs is attainable for y in (-freq, 0)
    r = solve_yield(bt, 0, float(bt.dirty(np.array([y]))[0]))
    assert r.converged and abs(r.yield_ - y) < 1e-9


def test_solver_works_with_many_bonds_via_csr_offsets():
    cfs = [build_cashflows(B, date(2025, 4, 15)), build_cashflows(B, date(2026, 1, 15)),
           build_cashflows(Bond(date(2024, 1, 1), date(2034, 1, 1), Dec("0.05"), 4), date(2024, 6, 1))]
    bt = Batch(cfs)
    ys = np.array([0.04, 0.09, 0.07])
    d = bt.dirty(ys)
    for i in range(3):
        assert abs(solve_yield(bt, i, float(d[i])).yield_ - ys[i]) < 1e-9


def test_modified_following_backward_roll_before_settlement_rejected():
    # 2024-06-29 is a Saturday; modified-following rolls the final payment back to Fri 06-28.
    from src.schedule import BDC
    b = Bond(date(2023, 6, 29), date(2024, 6, 29), Dec("0.08"), 1, bdc=BDC.MOD_FOLLOWING)
    with pytest.raises(ValueError, match="adjusted payment date"):
        build_cashflows(b, date(2024, 6, 28))
    assert build_cashflows(b, date(2024, 6, 27)).pay_dates[-1] == date(2024, 6, 28)  # day before still fine


def test_cashflow_decimals_use_50_digit_precision():
    b = Bond(date(2024, 1, 1), date(2029, 1, 1), Dec("0.07"), 2, daycount=DayCount.ACT_365F)
    acc = build_cashflows(b, date(2024, 3, 7)).accrued
    assert len(acc.as_tuple().digits) > 40  # not truncated to the default 28 digits


@pytest.mark.parametrize("p,q", [(np.ones((2, 2)), np.ones((2, 2))), ([1, 2, np.nan], [1, 2, 3]),
                                 ([1, 2, np.inf], [1, 2, 3]), ([1, 2, 3], [1, 2, np.nan])])
def test_elasticity_rejects_malformed_input(p, q):
    with pytest.raises(ValueError):
        estimate_elasticity(p, q)
