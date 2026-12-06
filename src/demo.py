"""End-to-end demo + benchmark on data/sample_bonds.csv (run via `make run`)."""
from __future__ import annotations
import csv, statistics, time
from datetime import date
from decimal import Decimal
from pathlib import Path
import numpy as np

from .bond import Bond, build_cashflows
from .daycount import DayCount
from .elasticity import estimate_elasticity
from .pricing import Batch, price_ref
from .schedule import BDC
from .solver import solve_yield

DATA = Path(__file__).resolve().parent.parent / "data" / "sample_bonds.csv"


def load(path=DATA):
    rows = []
    with open(path, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            b = Bond(date.fromisoformat(r["issue"]), date.fromisoformat(r["maturity"]), Decimal(r["coupon"]),
                     int(r["freq"]), Decimal(100), DayCount(r["daycount"]), BDC(r["bdc"]))
            rows.append((b, date.fromisoformat(r["settle"]), Decimal(r["yield"])))
    return rows


def main():
    rows = load()
    cfs = [build_cashflows(b, s) for b, s, _ in rows]
    ys = np.array([float(y) for _, _, y in rows])
    batch = Batch(cfs)
    vec = batch.clean(ys)
    ref = np.array([float(price_ref(b, s, y)["clean"]) for b, s, y in rows])
    print(f"bonds={len(rows)}  max |vectorised - Decimal| = {np.max(np.abs(vec - ref)):.3e}")
    bad = 0
    dirty_all = batch.dirty(ys)  # computed once, not once per bond
    for i in range(len(rows)):
        r = solve_yield(batch, i, float(dirty_all[i]))
        bad += (not r.converged) or abs(r.yield_ - ys[i]) > 1e-9
    print(f"yield round-trip failures: {bad}/{len(rows)}")

    # --- throughput benchmark: replicate sample to 100k bonds ---
    reps = 100_000 // len(cfs) + 1
    big = Batch((cfs * reps)[:100_000])
    yb = np.tile(ys, reps)[:100_000]
    times = []
    for _ in range(20):
        t = time.perf_counter(); big.clean(yb); times.append(time.perf_counter() - t)
    med = statistics.median(times)
    print(f"vectorised: 100,000 bonds in {med*1e3:.1f} ms (median of 20) = {100_000/med:,.0f} bonds/s")
    lat = []
    for b, s, y in rows * 5:
        t = time.perf_counter(); price_ref(b, s, y); lat.append((time.perf_counter() - t) * 1e6)
    lat.sort(); q = lambda p: lat[int(p * (len(lat) - 1))]
    print(f"Decimal reference single-bond latency us: p50={q(.5):.0f} p95={q(.95):.0f} p99={q(.99):.0f}")

    t = time.perf_counter()
    for b, s, _ in rows * 10:
        build_cashflows(b, s)
    dt = time.perf_counter() - t
    print(f"cash-flow construction (pure Python, uncached): {len(rows)*10/dt:,.0f} bonds/s  <- end-to-end bottleneck")

    rng = np.random.default_rng(42)
    p = rng.uniform(60, 140, 500); q_ = 1e6 * p ** -1.8 * rng.lognormal(0, 0.1, 500)
    e = estimate_elasticity(p, q_)
    print(f"elasticity (synthetic, true -1.8): {e.epsilon:.3f}  95% CI ({e.ci95[0]:.3f}, {e.ci95[1]:.3f})")


if __name__ == "__main__":
    main()
