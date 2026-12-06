"""FastAPI service: POST /price, POST /price/batch, POST /elasticity, GET / (single-page UI).

/price         exact 50-digit Decimal reference path (audit-grade).
/price/batch   float64 NumPy vectorised path (throughput); validated against the reference in tests.
"""
from __future__ import annotations
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .bond import Bond, CashFlows, build_cashflows
from .daycount import DayCount
from .elasticity import estimate_elasticity
from .pricing import Batch, dirty_price_ref
from .schedule import BDC, Calendar
from .solver import solve_yield

app = FastAPI(title="Yubi Bond Pricing Engine", version="1.1.0")
MAX_BATCH = 10_000
_EXPECTED = (ValueError, StopIteration, ArithmeticError)  # -> HTTP 422 / per-item error, never 500


class BondIn(BaseModel):
    issue_date: date
    maturity_date: date
    settlement_date: date
    coupon_rate: Decimal = Field(ge=0, description="annual, e.g. 0.0825")
    freq: Literal[1, 2, 4, 12] = 2
    face: Decimal = Field(Decimal(100), gt=0)
    daycount: DayCount = DayCount.THIRTY_360_US
    bdc: BDC = BDC.NONE
    eom: bool = True
    holidays: list[date] = []
    yield_: Decimal | None = Field(None, alias="yield", description="annual yield (decimal)")
    clean_price: Decimal | None = Field(None, gt=0)


class ElasticityIn(BaseModel):
    prices: list[float]
    quantities: list[float]


def _fmt(x) -> str:
    """Fixed-point 8dp string (never scientific notation, e.g. no '0E-8')."""
    if isinstance(x, Decimal):
        return format(x.quantize(Decimal("1e-8")), "f")
    return f"{x:.8f}"


def _prepare(b: BondIn) -> tuple[Bond, CashFlows]:
    if (b.yield_ is None) == (b.clean_price is None):
        raise ValueError("provide exactly one of 'yield' or 'clean_price'")
    bond = Bond(b.issue_date, b.maturity_date, b.coupon_rate, b.freq, b.face, b.daycount,
                b.bdc, Calendar(frozenset(b.holidays)), b.eom)
    return bond, build_cashflows(bond, b.settlement_date)


def _cf_table(cf: CashFlows) -> list[dict]:
    return [{"date": d.isoformat(), "amount": _fmt(a)} for d, a in zip(cf.pay_dates, cf.amounts)]


def _price_one(b: BondIn) -> dict:
    _, cf = _prepare(b)
    batch = Batch([cf])
    if b.yield_ is None:
        res = solve_yield(batch, 0, float(b.clean_price + cf.accrued))
        if not res.converged:
            raise ValueError("yield solver did not converge")
        y = Decimal(repr(res.yield_))
    else:
        y = b.yield_
    dirty = dirty_price_ref(cf, y)  # reuses the already-built cash flows
    r = batch.risk(np.array([float(y)]))
    return {
        "engine": "decimal-reference", "yield": str(y), "clean_price": _fmt(dirty - cf.accrued),
        "dirty_price": _fmt(dirty), "accrued_interest": _fmt(cf.accrued),
        "macaulay_duration": float(r["macaulay"][0]), "modified_duration": float(r["modified"][0]),
        "convexity": float(r["convexity"][0]), "dv01": float(r["dv01"][0]),
        "cashflows": _cf_table(cf),
    }


@app.post("/price")
def price(b: BondIn) -> dict:
    try:
        return _price_one(b)
    except _EXPECTED as e:
        raise HTTPException(422, str(e))


@app.post("/price/batch")
def price_batch(bs: list[BondIn]) -> list[dict]:
    """One vectorised pass over all valid bonds; invalid bonds get an {'error', 'index'} entry."""
    if len(bs) > MAX_BATCH:
        raise HTTPException(413, f"max {MAX_BATCH} bonds per request")
    out: list[dict | None] = [None] * len(bs)
    ok: list[tuple[int, BondIn, CashFlows]] = []
    for i, b in enumerate(bs):
        try:
            ok.append((i, b, _prepare(b)[1]))
        except _EXPECTED as e:
            out[i] = {"error": str(e), "index": i}
    if ok:
        batch = Batch([cf for _, _, cf in ok])
        ys = np.zeros(len(ok))
        good = np.ones(len(ok), dtype=bool)
        for j, (i, b, cf) in enumerate(ok):
            try:
                if b.yield_ is not None:
                    ys[j] = float(b.yield_)
                else:
                    res = solve_yield(batch, j, float(b.clean_price + cf.accrued))
                    if not res.converged:
                        raise ValueError("yield solver did not converge")
                    ys[j] = res.yield_
                if not (np.isfinite(ys[j]) and 1 + ys[j] / cf.freq > 0):
                    raise ValueError("yield must be finite and > -freq")
            except _EXPECTED as e:
                good[j], ys[j] = False, 0.0
                out[i] = {"error": str(e), "index": i}
        dirty, risk = batch.dirty(ys), batch.risk(ys)
        for j, (i, _, cf) in enumerate(ok):
            if good[j]:
                out[i] = {
                    "engine": "float64-vectorised", "yield": repr(float(ys[j])),
                    "clean_price": _fmt(float(dirty[j]) - float(cf.accrued)), "dirty_price": _fmt(float(dirty[j])),
                    "accrued_interest": _fmt(cf.accrued),
                    "macaulay_duration": float(risk["macaulay"][j]), "modified_duration": float(risk["modified"][j]),
                    "convexity": float(risk["convexity"][j]), "dv01": float(risk["dv01"][j]),
                    "cashflows": _cf_table(cf),
                }
    return out  # type: ignore[return-value]


@app.post("/elasticity")
def elasticity(body: ElasticityIn) -> dict:
    try:
        e = estimate_elasticity(body.prices, body.quantities)
    except _EXPECTED as ex:
        raise HTTPException(422, str(ex))
    return {"epsilon": e.epsilon, "stderr": e.stderr, "ci95": list(e.ci95), "n": e.n, "r2": e.r2}


@app.get("/", response_class=HTMLResponse)
def ui() -> str:
    return (Path(__file__).parent / "ui.html").read_text(encoding="utf-8")
