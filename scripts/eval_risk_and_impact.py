"""Evaluate anomaly detection precision/recall and 28-day policy impact."""

from pathlib import Path

import pandas as pd

from app.risk.impact import evaluate_anomaly_detection, simulate_policy_impact

PROC = Path("data/processed")
IMPACT_DOC = Path("docs/impact.md")


def main() -> None:
    inv = pd.read_parquet(PROC / "inventory_snapshots.parquet")
    sales = pd.read_parquet(PROC / "sales_daily.parquet")
    products = pd.read_parquet(PROC / "products.parquet")
    suppliers = pd.read_parquet(PROC / "suppliers.parquet")
    sku_sup = pd.read_parquet(PROC / "sku_supplier.parquet")
    pos = pd.read_parquet(PROC / "purchase_orders.parquet")
    inj = pd.read_parquet(PROC / "injected_anomalies.parquet")
    fc_path = PROC / "forecasts.parquet"
    forecasts = pd.read_parquet(fc_path) if fc_path.exists() else None

    det = evaluate_anomaly_detection(inv, sales, suppliers, sku_sup, pos, inj)
    impact = simulate_policy_impact(sales, products, suppliers, sku_sup, forecasts)

    b, m = impact["baseline"], impact["ml_policy"]
    so_change = (
        ((m["stockout_days"] - b["stockout_days"]) / b["stockout_days"]) * 100.0
        if b["stockout_days"] > 0
        else 0.0
    )
    inv_change = (
        ((m["avg_inventory_value"] - b["avg_inventory_value"]) / b["avg_inventory_value"])
        * 100.0
        if b["avg_inventory_value"] > 0
        else 0.0
    )

    report = f"""# Risk Engine & 28-Day Policy Impact Report

## 1. Anomaly Detection vs Injected Ground Truth
- **Precision:** {det['precision']:.2%} (TP={det['tp']}, FP={det['fp']})
- **Recall:** {det['recall']:.2%} (FN={det['fn']})

## 2. 28-Day Policy Impact Simulation
| Metric | Baseline Policy (`Z=1.0`) | ML Quantile Policy | Change |
| :--- | ---: | ---: | ---: |
| Stockout SKU-Days | {b['stockout_days']} ({b['stockout_pct']}%) | {m['stockout_days']} ({m['stockout_pct']}%) | {so_change:+.1f}% |
| Lost Units | {b['lost_units']} | {m['lost_units']} | {m['lost_units'] - b['lost_units']:+d} |
| Avg Inventory Value ($) | {b['avg_inventory_value']:,.2f} | {m['avg_inventory_value']:,.2f} | {inv_change:+.1f}% |

**Measured Headline:** Stockout days changed by **{so_change:+.1f}%** and average inventory value changed by **{inv_change:+.1f}%** versus the baseline policy.
"""
    IMPACT_DOC.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()