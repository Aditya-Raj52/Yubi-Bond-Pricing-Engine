# Yubi Challenge – Problem 1: High-Precision Bond Pricing Engine

## Run (one command, ~1 minute)
```
make run
```
Builds the pinned Docker image, runs all 68 tests (unit, edge-case, property-based, QuantLib parity),
then prices `data/sample_bonds.csv` and prints parity, round-trip and throughput benchmarks.
Other targets: `make serve` (API + UI at http://localhost:8000, docs at /docs), `make local` (no Docker).

**Live demo (optional):** <https://yubi-bond-pricing-engine-xudp.onrender.com/>
> Hosted on Render's free tier, which sleeps when idle. If the page doesn't load right away,
> wait 30–60 seconds for it to wake up, then refresh. The official way to run and evaluate
> this project is the one-command run above.

## Execution flow
```
term sheet (Bond) ─► schedule.py  (backward from maturity, EOM rule, calendar + BDC)
                 ─► daycount.py   (exact Fraction year-fractions)
                 ─► bond.py       build_cashflows(): amounts, discount exponents, accrued
                       ├─► pricing.py  Decimal reference path  (50-digit, exact)
                       └─► pricing.py  Batch: NumPy vectorised path (bincount over flattened CFs)
                 ─► solver.py     yield from price (safeguarded Newton + bisection bracket)
                 ─► Batch.risk    Macaulay/modified duration, convexity, DV01
                 ─► elasticity.py log-log OLS elasticity with 95% CI
                 ─► api.py / ui.html   FastAPI: POST /price (Decimal), POST /price/batch (vectorised),
                                       POST /elasticity, GET / (UI)
```
Both pricing paths consume the *same* cash-flow object, so any disagreement is purely numerical.

## Conventions
- Price: `P = Σ CF_i / (1 + y/f)^(w+i)`, `w` = remaining fraction of current period (street/ICMA).
- Day counts: 30/360 US (NASD, with Feb rules), 30E/360, ACT/360, ACT/365F, ACT/ACT ISDA.
- Regular coupons = `face·rate/f`; first-period stubs are pro-rated from issue.
- Business-day adjustment affects **payment dates only**; accrual/discounting use unadjusted dates.
- If a business-day roll puts an unpaid coupon on/before settlement (modified-following rolls backward), the
  request is rejected rather than guessing cum/ex-coupon treatment.
- Zero-length periods (e.g. 30th→31st under 30/360) have year-fraction 0, so a stub there pays a 0 coupon.
- Holidays are supplied as data (`Calendar(frozenset)`), never hardcoded.

## Layout
`src/` engine + API · `tests/` unit/edge/property/oracle tests · `data/` sample bonds · `Dockerfile`, `Makefile`, pinned `requirements*.txt`.
