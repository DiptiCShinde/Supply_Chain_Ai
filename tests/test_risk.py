"""Unit tests for inventory risk formulas and risk engine rules."""

import pandas as pd

from app.risk.engine import (
    days_of_cover,
    evaluate_risks,
    lead_time_demand,
    reorder_point,
    safety_stock,
    stockout_probability,
)


def test_inventory_formulas():
    assert lead_time_demand(4.0, 5.0) == 20.0
    assert safety_stock(2.0, 4.0, z=1.5) == 6.0
    assert reorder_point(4.0, 2.0, 4.0, z=1.5) == 22.0
    assert days_of_cover(30.0, 5.0) == 6.0
    assert days_of_cover(30.0, 0.0) == 999.0


def test_stockout_probability_is_monotonic_and_bounded():
    low_stock = stockout_probability(2.0, p10_lead=5.0, p50_lead=10.0, p90_lead=20.0)
    mid_stock = stockout_probability(10.0, p10_lead=5.0, p50_lead=10.0, p90_lead=20.0)
    high_stock = stockout_probability(30.0, p10_lead=5.0, p50_lead=10.0, p90_lead=20.0)

    assert 0.0 <= high_stock < mid_stock < low_stock <= 1.0


def test_evaluate_risks_flags_stockout_overstock_and_supplier():
    inv = pd.DataFrame(
        [
            {"sku_id": "A", "location_id": "CA_1", "date": "2026-01-28", "on_hand": 1, "on_order": 0},
            {"sku_id": "B", "location_id": "CA_1", "date": "2026-01-28", "on_hand": 200, "on_order": 0},
        ]
    )
    sales = pd.DataFrame(
        [
            {"sku_id": "A", "location_id": "CA_1", "date": f"2026-01-{d:02d}", "units": 5}
            for d in range(1, 29)
        ]
        + [
            {"sku_id": "B", "location_id": "CA_1", "date": f"2026-01-{d:02d}", "units": 1}
            for d in range(1, 29)
        ]
    )
    suppliers = pd.DataFrame(
        [
            {
                "supplier_id": "SUP_01",
                "name": "Slow Co",
                "avg_lead_days": 7,
                "lead_std": 2.5,
                "reliability": 0.80,
                "moq": 10,
            }
        ]
    )
    sku_sup = pd.DataFrame(
        [
            {"sku_id": "A", "supplier_id": "SUP_01", "is_primary": True, "unit_cost": 5.0},
            {"sku_id": "B", "supplier_id": "SUP_01", "is_primary": True, "unit_cost": 5.0},
        ]
    )
    pos = pd.DataFrame(
        [
            {
                "po_id": "PO_1",
                "sku_id": "A",
                "location_id": "CA_1",
                "supplier_id": "SUP_01",
                "order_date": "2026-01-01",
                "promised_date": "2026-01-08",
                "received_date": "2026-01-15",
                "qty": 20,
            },
            {
                "po_id": "PO_2",
                "sku_id": "A",
                "location_id": "CA_1",
                "supplier_id": "SUP_01",
                "order_date": "2026-01-10",
                "promised_date": "2026-01-17",
                "received_date": None,
                "qty": 20,
            },
        ]
    )

    alerts = evaluate_risks(inv, sales, suppliers, sku_sup, pos)
    types = set(alerts["risk_type"])
    assert "STOCKOUT" in types
    assert "OVERSTOCK" in types
    assert "SUPPLIER_RISK" in types
    assert all(isinstance(ev, dict) and len(ev) > 0 for ev in alerts["evidence"])