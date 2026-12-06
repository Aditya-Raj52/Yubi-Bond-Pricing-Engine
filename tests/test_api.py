import pytest
from fastapi.testclient import TestClient
from src.api import app

c = TestClient(app)
BASE = dict(issue_date="2024-01-15", maturity_date="2029-01-15", settlement_date="2025-07-15",
            coupon_rate="0.08", freq=2, daycount="30/360US")


def test_price_at_par():
    r = c.post("/price", json={**BASE, "yield": "0.08"}).json()
    assert r["clean_price"] == "100.00000000"
    assert r["accrued_interest"] == "0.00000000"  # fixed-point, never "0E-8"


def test_yield_from_price_roundtrip():
    r1 = c.post("/price", json={**BASE, "yield": "0.0937"}).json()
    r2 = c.post("/price", json={**BASE, "clean_price": r1["clean_price"]}).json()
    assert abs(float(r2["yield"]) - 0.0937) < 1e-7


def test_validation_errors():
    assert c.post("/price", json={**BASE}).status_code == 422
    assert c.post("/price", json={**BASE, "yield": "0.08", "settlement_date": "2030-01-01"}).status_code == 422
    assert c.post("/price", json={**BASE, "yield": "0.08", "freq": 5}).status_code == 422


def test_batch_isolates_errors():
    r = c.post("/price/batch", json=[{**BASE, "yield": "0.08"}, {**BASE, "settlement_date": "2031-01-01", "yield": "0.08"}]).json()
    assert "clean_price" in r[0] and "error" in r[1]


def test_ui_served():
    assert "Bond Pricing Engine" in c.get("/").text


STUB = dict(issue_date="2024-03-30", maturity_date="2025-03-31", settlement_date="2024-03-30",
            coupon_rate="0.08", freq=12, daycount="30/360US")


@pytest.mark.parametrize("dc", ["30/360US", "30E/360"])
def test_one_day_30th_to_31st_stub_does_not_crash(dc):
    # Regression: year_fraction(30th, 31st) == 0 under 30/360 -> ZeroDivisionError -> HTTP 500
    r = c.post("/price", json={**STUB, "daycount": dc, "yield": "0.07"})
    assert r.status_code == 200 and float(r.json()["clean_price"]) > 0
    rb = c.post("/price/batch", json=[{**STUB, "daycount": dc, "yield": "0.07"}]).json()
    assert "clean_price" in rb[0]


@pytest.mark.parametrize("face", ["0", "-100"])
def test_non_positive_face_rejected(face):
    assert c.post("/price", json={**BASE, "yield": "0.08", "face": face}).status_code == 422
    # schema-level violation: the request is rejected outright (422), never priced
    assert c.post("/price/batch", json=[{**BASE, "yield": "0.08", "face": face}]).status_code == 422


def test_batch_uses_vectorised_engine_and_matches_reference():
    items = [{**BASE, "yield": y} for y in ("0.05", "0.08", "0.12")] + [{**BASE, "clean_price": "97.5"}]
    batch = c.post("/price/batch", json=items).json()
    for item, rb in zip(items, batch):
        assert rb["engine"] == "float64-vectorised"
        rs = c.post("/price", json=item).json()
        assert rs["engine"] == "decimal-reference"
        assert abs(float(rb["clean_price"]) - float(rs["clean_price"])) < 1e-7
        assert abs(float(rb["dv01"]) - float(rs["dv01"])) < 1e-9


def test_batch_isolates_every_kind_of_error():
    good = {**BASE, "yield": "0.08"}
    bad = [{**BASE}, {**BASE, "yield": "0.08", "settlement_date": "2031-01-01"},
           {**BASE, "clean_price": "1e-100"}]
    out = c.post("/price/batch", json=[good, *bad, good]).json()
    assert "clean_price" in out[0] and "clean_price" in out[-1]
    assert all("error" in o for o in out[1:-1])


def test_eom_is_exposed():
    base = dict(issue_date="2023-08-31", maturity_date="2025-02-28", settlement_date="2023-09-01",
                coupon_rate="0.08", freq=2, daycount="ACT/365F", yield_="0.08")
    base["yield"] = base.pop("yield_")
    on = c.post("/price", json={**base, "eom": True}).json()["cashflows"]
    off = c.post("/price", json={**base, "eom": False}).json()["cashflows"]
    assert on != off


def test_elasticity_endpoint():
    ok = c.post("/elasticity", json={"prices": [98, 99, 100, 101, 102], "quantities": [1210, 1150, 1100, 1040, 1000]})
    assert ok.status_code == 200 and ok.json()["epsilon"] < 0
    assert c.post("/elasticity", json={"prices": [1, 1, 1], "quantities": [1, 2, 3]}).status_code == 422
