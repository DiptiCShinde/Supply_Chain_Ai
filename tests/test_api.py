"""API endpoint tests using an in-memory SQLite database."""

import datetime as dt

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.cache import cache_clear
from app.config import settings
from app.db import Base, get_db
from app.main import app
from app.models import (
    Forecast,
    InventorySnapshot,
    Product,
    PurchaseOrder,
    RiskAlert,
    Supplier,
)

engine = create_engine(
    "sqlite:///:memory:",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSession = sessionmaker(bind=engine)


def setup_test_db():
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    db = TestingSession()
    db.add(Product(sku_id="SKU_1", category="FOODS", dept="FOODS_1", avg_price=3.5))
    db.add(
        Supplier(
            supplier_id="SUP_01",
            name="Supplier 1",
            avg_lead_days=5,
            lead_std=1.0,
            reliability=0.9,
            moq=10,
        )
    )
    db.add(
        InventorySnapshot(
            sku_id="SKU_1",
            location_id="CA_1",
            date=dt.date(2026, 1, 28),
            on_hand=2,
            on_order=0,
            stockout=True,
            lost_units=3,
        )
    )
    db.add(
        Forecast(
            sku_id="SKU_1",
            location_id="CA_1",
            date=dt.date(2026, 1, 28),
            units=5,
            p10=2.0,
            p50=5.0,
            p90=8.0,
        )
    )
    db.add(
        RiskAlert(
            sku_id="SKU_1",
            location_id="CA_1",
            risk_type="STOCKOUT",
            risk_score=88.5,
            severity="HIGH",
            evidence={"on_hand": 2, "days_of_cover": 0.4},
        )
    )
    db.add(
        PurchaseOrder(
            po_id="PO_000001",
            sku_id="SKU_1",
            location_id="CA_1",
            supplier_id="SUP_01",
            order_date=dt.date(2026, 1, 10),
            promised_date=dt.date(2026, 1, 15),
            received_date=dt.date(2026, 1, 18),
            qty=20,
        )
    )
    db.commit()
    db.close()


def override_get_db():
    db = TestingSession()
    try:
        yield db
    finally:
        db.close()


setup_test_db()
app.dependency_overrides[get_db] = override_get_db
client = TestClient(app)


def test_core_endpoints():
    cache_clear()
    assert client.get("/").status_code == 200
    assert client.get("/skus").json()[0]["sku_id"] == "SKU_1"
    assert client.get("/inventory").json()[0]["on_hand"] == 2
    assert client.get("/forecasts/SKU_1").json()[0]["p50"] == 5.0
    assert client.get("/risks?severity=HIGH").json()[0]["risk_type"] == "STOCKOUT"
    sup = client.get("/suppliers/SUP_01/performance").json()
    assert sup["late_rate"] == 1.0


def test_not_found_and_auth():
    assert client.get("/forecasts/MISSING").status_code == 404
    assert client.get("/suppliers/MISSING/performance").status_code == 404
    assert client.post("/cache/clear").status_code == 401
    ok = client.post("/cache/clear", headers={"X-API-Key": settings.api_key})
    assert ok.status_code == 200