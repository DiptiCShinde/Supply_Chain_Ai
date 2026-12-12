"""Run the risk engine on processed data and save risk_alerts.parquet."""

from pathlib import Path

import pandas as pd

from app.risk.engine import evaluate_risks

PROC = Path("data/processed")


def main() -> None:
    inv = pd.read_parquet(PROC / "inventory_snapshots.parquet")
    sales = pd.read_parquet(PROC / "sales_daily.parquet")
    suppliers = pd.read_parquet(PROC / "suppliers.parquet")
    sku_sup = pd.read_parquet(PROC / "sku_supplier.parquet")
    pos = pd.read_parquet(PROC / "purchase_orders.parquet")
    fc_path = PROC / "forecasts.parquet"
    forecasts = pd.read_parquet(fc_path) if fc_path.exists() else None

    alerts = evaluate_risks(
        inv, sales, suppliers, sku_sup, pos, forecasts_df=forecasts
    )
    alerts.to_parquet(PROC / "risk_alerts.parquet", index=False)

    print(f"Total alerts flagged: {len(alerts)}")
    if len(alerts) > 0:
        print("\nCounts by risk_type & severity:")
        print(alerts.groupby(["risk_type", "severity"]).size())
        print("\nTop 10 Highest-Risk Alerts:")
        print(
            alerts[["sku_id", "location_id", "risk_type", "risk_score", "severity"]]
            .head(10)
            .to_string(index=False)
        )


if __name__ == "__main__":
    main()