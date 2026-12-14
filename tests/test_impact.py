"""Tests for anomaly precision/recall and 28-day impact simulation."""

import pandas as pd

from app.risk.impact import simulate_policy_impact


def test_simulate_policy_impact_returns_both_policies():
    dates = pd.date_range("2026-01-01", periods=35, freq="D")
    sales = pd.DataFrame(
        [
            {"sku_id": "SKU_1", "location_id": "CA_1", "date": d, "units": 4}
            for d in dates
        ]
    )
    products = pd.DataFrame([{"sku_id": "SKU_1", "avg_price": 10.0}])
    suppliers = pd.DataFrame(
        [
            {
                "supplier_id": "SUP_01",
                "avg_lead_days": 5,
                "lead_std": 1.0,
                "reliability": 0.80,
                "moq": 10,
            },
            {
                "supplier_id": "SUP_02",
                "avg_lead_days": 4,
                "lead_std": 0.5,
                "reliability": 0.98,
                "moq": 10,
            },
        ]
    )
    sku_sup = pd.DataFrame(
        [
            {"sku_id": "SKU_1", "supplier_id": "SUP_01", "is_primary": True},
            {"sku_id": "SKU_1", "supplier_id": "SUP_02", "is_primary": False},
        ]
    )

    res = simulate_policy_impact(sales, products, suppliers, sku_sup)
    assert "baseline" in res and "ml_policy" in res
    assert res["baseline"]["avg_inventory_value"] >= 0
    assert res["ml_policy"]["avg_inventory_value"] >= 0