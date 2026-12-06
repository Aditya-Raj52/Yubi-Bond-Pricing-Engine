# Problem 1 – High-Precision Bond Pricing Engine 
**Candidate Name:** ADITYA RAJ

**Institution & Roll Identifier:** Vellore Institute Of Technology, Bhopal | 23BCE10528

**GitHub Repository Link:** <https://github.com/Aditya-Raj52/Yubi-Bond-Pricing-Engine/>

**Target Commit Hash:** <ea2dc6465e0b95df2dbe9ed4cecfc0054507d2f6>

## 1. Problem Definition
Price fixed-income instruments deterministically from term-sheet conventions (day-count, schedule, business-day rules); return yield, risk measures and a demand-elasticity estimate at high throughput, with provable numerical correctness.

## 2. Solution Approach
User flow: enter term sheet and settlement → schedule and cash flows → price from yield, or yield from clean price → duration/convexity/DV01 → cash-flow table and price-yield curve.
Trade-offs: exact 50-digit `Decimal` reference path (`/price`) vs float64 NumPy path (`/price/batch`); a parity test bridges them. Business-day adjustment moves payment dates only; accrual and discounting use unadjusted dates (street convention).

## 3. User Interface
Single page (`GET /`): full term-sheet form (face, EOM, holidays included), result block, cash-flow table, SVG price-yield curve (one batch request), elasticity panel. `/docs` is auto-generated.
Live demo: <https://yubi-bond-pricing-engine-xudp.onrender.com/> (free tier, first load may take ~60 s)

## 4. Architecture & Technical Approach
- Dirty price `P = Σ CF_i /(1+y/f)^(w+i)`, `w = 1 − accrued fraction`; clean = dirty − accrued.
- Day counts return exact `Fraction`s; cash flows are built at 50-digit Decimal precision. Zero-length periods are handled explicitly.
- Schedules are built backward from maturity with an EOM rule; stubs are pro-rated.
- Both paths consume one cash-flow object. The vectorised path flattens all bonds into CSR arrays and prices with `np.bincount` (`log1p` for accuracy), with no per-bond Python loop.
- Yield solver: Newton safeguarded by a bisection bracket. Price is strictly decreasing on y > −f, so a bracket exists for any positive finite price; the stop test scales with ULP(y).
- Elasticity: ε = d ln Q / d ln P by log-log OLS, 95% CI (normal approximation). **Assumption:** the brief does not define the data, so ε is estimated from observed (price, quantity) pairs.

## 5. Invariants & Edge Cases
68 tests. Hypothesis properties (100–150 random bonds each): par at y = coupon on a coupon date; price strictly decreasing in y; `solve_yield(price(y)) = y`; vectorised = Decimal within 1e-9; payment dates non-decreasing; DV01/convexity match finite differences.
Edge cases: leap days, Feb 28–31, EOM, holiday and modified-following rolls (rejected if payment ≤ settlement), zero-length 30→31 stubs, zero coupon, settlement on a coupon date, one day before maturity, face ≤ 0, NaN/Inf/out-of-domain yields (all raise `ValueError`, never NaN output), unattainable prices, malformed elasticity input, batch error isolation, no HTTP 500 on bad input.
Oracle: 200 bonds each for 30/360 US and 30E/360 match QuantLib within 1e-6, covering both stub and regular schedules (counted in-test).

## 6. Benchmarks
Environment: 1 vCPU Intel Xeon 2.3 GHz, Python 3.12, NumPy 2.5.5; 300 seeded synthetic bonds, tiled to 100k. Figures vary run to run.
- Vectorised pricing kernel: 100,000 bonds in ≈15–37 ms (≈2.7–6.9 M bonds/s, median of 20).
- Cash-flow construction (pure Python, uncached): ≈14 k bonds/s: the true end-to-end bottleneck.
- `/price/batch`, 2,000 bonds incl. HTTP, validation, JSON: ≈6 k bonds/s.
- Decimal reference, single bond: p50 ≈ 0.65 ms, p95 ≈ 5.5 ms, p99 ≈ 8.5 ms.
- Max |vectorised − Decimal| ≈ 1e-13; 0/300 yield round-trip failures.
- Elasticity, synthetic (true −1.8): −1.810, CI (−1.847, −1.773); CI coverage 94.6% over 2,000 simulations.

## 7. Trade-offs & Scalability
- float64 is not bit-exact; it is bounded against Decimal. Exactness costs ≈100× latency, so it is the audit path.
- Convention difference vs QuantLib: it discounts with `(1+y/f)^(f·yearfrac)` and pays stubs as `rate·yearfrac`; we use whole coupon periods and pro-rate `rate/f`. They coincide when all schedule dates have day ≤ 27 (the oracle regime); days 28–31 differ by convention, not error.
- Not implemented: amortising or floating coupons, ACT/ACT ICMA, real holiday calendars, ex-coupon periods.
- At 10×: cash-flow construction dominates. Remediation: cache schedules by term-sheet hash, move construction to Rust/Numba, shard batches across processes, share arrays via Arrow.

## 8. AI Assistance Audit Log
Tools: Claude (design, code, tests). All output was executed and tested.
Flawed AI output caught by testing/review:
1. QuantLib oracle used `Thirty360.BondBasis` while we implement NASD Feb rules (`USA`): 5/200 mismatches, all February month-ends. Fixed the oracle; a "day ≤ 28" scope was then also wrong (Feb 28 is month-end in non-leap years), narrowed to ≤ 27.
2. An independent review found: 30→31 stub under 30/360 gave a zero-length period and an HTTP 500; face ≤ 0 accepted; `Batch.risk` lacked domain guards and returned NaN; the solver's absolute width check stalls above |y| ≈ 8; and a precedence bug (`A and B or C`) in `test_price_at_par` silently skipped its main assertion. All fixed with regression tests (26 fail on the old code).
3. The parity test's "skip stubs" check never detected stubs (QuantLib's first date is always the issue date). Removed; stubs are now counted via `isRegular(1)`.
