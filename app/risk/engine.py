"""Supply-chain risk engine: stockout, overstock, and supplier-risk scoring."""

import numpy as np
import pandas as pd


def lead_time_demand(daily_demand: float, avg_lead_days: float) -> float:
    """Expected units sold while waiting for a replenishment order."""
    return max(0.0, float(daily_demand)) * max(0.0, float(avg_lead_days))


def safety_stock(
    daily_std: float, avg_lead_days: float, z: float = 1.65
) -> float:
    """Buffer stock to absorb demand spikes during supplier lead time."""
    return max(0.0, z * max(0.0, float(daily_std)) * np.sqrt(max(1.0, avg_lead_days)))


def reorder_point(
    daily_demand: float,
    daily_std: float,
    avg_lead_days: float,
    z: float = 1.65,
) -> float:
    """Inventory position threshold that triggers a new purchase order."""
    return lead_time_demand(daily_demand, avg_lead_days) + safety_stock(
        daily_std, avg_lead_days, z=z
    )


def days_of_cover(on_hand: float, daily_demand: float) -> float:
    """Estimated days current on-hand stock will last at expected daily demand."""
    if daily_demand <= 0.0:
        return 999.0
    return round(max(0.0, float(on_hand)) / float(daily_demand), 2)


def stockout_probability(
    inventory_position: float,
    p10_lead: float,
    p50_lead: float,
    p90_lead: float,
) -> float:
    """Estimate stockout probability from lead-time demand quantiles [P10, P50, P90]."""
    pos = max(0.0, float(inventory_position))
    if p90_lead <= 0.0:
        return 0.0
    if pos <= p10_lead:
        if p10_lead <= 0.0:
            return 0.90
        ratio = pos / p10_lead
        return round(float(np.clip(0.99 - 0.09 * ratio, 0.90, 0.99)), 4)
    if pos <= p50_lead:
        span = max(p50_lead - p10_lead, 1e-6)
        prob = 0.90 - 0.40 * ((pos - p10_lead) / span)
        return round(float(np.clip(prob, 0.50, 0.90)), 4)
    if pos <= p90_lead:
        span = max(p90_lead - p50_lead, 1e-6)
        prob = 0.50 - 0.40 * ((pos - p50_lead) / span)
        return round(float(np.clip(prob, 0.10, 0.50)), 4)

    excess_ratio = (pos - p90_lead) / max(p90_lead, 1e-6)
    return round(float(np.clip(0.10 * np.exp(-2.0 * excess_ratio), 0.0, 0.10)), 4)


def score_to_severity(score: float) -> str:
    """Map a 0-100 risk score into LOW, MEDIUM, or HIGH severity."""
    if score >= 70.0:
        return "HIGH"
    if score >= 40.0:
        return "MEDIUM"
    return "LOW"


def compute_supplier_metrics(
    suppliers_df: pd.DataFrame,
    sku_supplier_df: pd.DataFrame,
    pos_df: pd.DataFrame,
    as_of_date: pd.Timestamp,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-supplier lateness/overdue metrics and per-SKU single-source flags."""
    po = pos_df.copy()
    po["order_date"] = pd.to_datetime(po["order_date"])
    po["promised_date"] = pd.to_datetime(po["promised_date"])
    po["received_date"] = pd.to_datetime(po["received_date"])
    po = po[po["order_date"] <= as_of_date]

    received = po[po["received_date"].notna()].copy()
    if len(received) > 0:
        received["is_late"] = received["received_date"] > received["promised_date"]
        received["actual_lead"] = (
            received["received_date"] - received["order_date"]
        ).dt.days
        rec_stats = (
            received.groupby("supplier_id", as_index=False)
            .agg(
                total_received=("po_id", "count"),
                late_rate=("is_late", "mean"),
                actual_lead_std=("actual_lead", "std"),
            )
            .fillna({"actual_lead_std": 0.0})
        )
    else:
        rec_stats = pd.DataFrame(
            columns=["supplier_id", "total_received", "late_rate", "actual_lead_std"]
        )

    overdue = po[po["received_date"].isna() & (po["promised_date"] < as_of_date)]
    overdue_counts = (
        overdue.groupby("supplier_id", as_index=False)
        .agg(overdue_pos=("po_id", "count"))
        if len(overdue) > 0
        else pd.DataFrame(columns=["supplier_id", "overdue_pos"])
    )

    sup_metrics = (
        suppliers_df.merge(rec_stats, on="supplier_id", how="left")
        .merge(overdue_counts, on="supplier_id", how="left")
        .fillna(
            {
                "total_received": 0,
                "late_rate": 0.0,
                "actual_lead_std": 0.0,
                "overdue_pos": 0,
            }
        )
    )

    sup_counts = (
        sku_supplier_df.groupby("sku_id", as_index=False)
        .agg(supplier_count=("supplier_id", "count"))
    )
    primary = sku_supplier_df[sku_supplier_df["is_primary"]].merge(
        sup_counts, on="sku_id", how="left"
    )
    primary["is_single_source"] = primary["supplier_count"] <= 1
    return sup_metrics, primary[["sku_id", "supplier_id", "is_single_source"]]


def evaluate_risks(
    inventory_df: pd.DataFrame,
    sales_df: pd.DataFrame,
    suppliers_df: pd.DataFrame,
    sku_supplier_df: pd.DataFrame,
    pos_df: pd.DataFrame,
    forecasts_df: pd.DataFrame | None = None,
    as_of_date: pd.Timestamp | None = None,
    overstock_days_threshold: float = 60.0,
) -> pd.DataFrame:
    """Evaluate stockout, overstock, over-order, and supplier risks with evidence."""
    inv = inventory_df.copy()
    inv["date"] = pd.to_datetime(inv["date"])
    target_date = pd.to_datetime(as_of_date) if as_of_date else inv["date"].max()

    snap = inv[inv["date"] == target_date].copy()
    sales = sales_df.copy()
    sales["date"] = pd.to_datetime(sales["date"])
    recent_sales = sales[
        (sales["date"] <= target_date)
        & (sales["date"] > target_date - pd.Timedelta(days=28))
    ]
    demand_stats = (
        recent_sales.groupby(["sku_id", "location_id"], as_index=False)
        .agg(avg_daily_demand=("units", "mean"), daily_std=("units", "std"))
        .fillna({"daily_std": 0.0})
    )

    sup_metrics, sku_primary = compute_supplier_metrics(
        suppliers_df, sku_supplier_df, pos_df, target_date
    )

    df = (
        snap.merge(demand_stats, on=["sku_id", "location_id"], how="left")
        .merge(sku_primary, on="sku_id", how="left")
        .merge(sup_metrics, on="supplier_id", how="left")
        .fillna({"avg_daily_demand": 0.0, "daily_std": 0.0, "is_single_source": True})
    )

    if forecasts_df is not None and len(forecasts_df) > 0:
        fc = forecasts_df.copy()
        fc_avg = fc.groupby(["sku_id", "location_id"], as_index=False)[
            ["p10", "p50", "p90"]
        ].mean()
        df = df.merge(fc_avg, on=["sku_id", "location_id"], how="left")

    # Recent max PO quantity per SKU-location in last 14 days for over-order detection
    po = pos_df.copy()
    po["order_date"] = pd.to_datetime(po["order_date"])
    recent_po = po[
        (po["order_date"] <= target_date)
        & (po["order_date"] > target_date - pd.Timedelta(days=14))
    ]
    po_max = (
        recent_po.groupby(["sku_id", "location_id"], as_index=False)
        .agg(max_recent_po_qty=("qty", "max"))
        if len(recent_po) > 0
        else pd.DataFrame(columns=["sku_id", "location_id", "max_recent_po_qty"])
    )
    df = df.merge(po_max, on=["sku_id", "location_id"], how="left").fillna(
        {"max_recent_po_qty": 0}
    )

    alerts = []
    for row in df.itertuples(index=False):
        lead = float(getattr(row, "avg_lead_days", 7))
        mu = float(row.avg_daily_demand)
        sd = float(row.daily_std)
        position = float(row.on_hand + row.on_order)

        p10_d = float(getattr(row, "p10", np.nan))
        p50_d = float(getattr(row, "p50", np.nan))
        p90_d = float(getattr(row, "p90", np.nan))
        if np.isnan(p50_d):
            p10_lead = max(0.0, (mu - sd) * lead)
            p50_lead = mu * lead
            p90_lead = (mu + 1.28 * sd) * lead
        else:
            p10_lead = p10_d * lead
            p50_lead = p50_d * lead
            p90_lead = p90_d * lead

        rop = round(reorder_point(mu, sd, lead), 2)
        doc = days_of_cover(row.on_hand, mu)
        so_prob = stockout_probability(position, p10_lead, p50_lead, p90_lead)

        # 1. Stockout risk
        if (so_prob >= 0.45 or position <= rop) and mu > 0:
            score = round(min(100.0, max(so_prob * 100.0, 45.0 if position <= rop else 0.0)), 1)
            alerts.append(
                {
                    "sku_id": row.sku_id,
                    "location_id": row.location_id,
                    "risk_type": "STOCKOUT",
                    "risk_score": score,
                    "severity": score_to_severity(score),
                    "evidence": {
                        "on_hand": int(row.on_hand),
                        "on_order": int(row.on_order),
                        "inventory_position": int(position),
                        "reorder_point": rop,
                        "days_of_cover": doc,
                        "stockout_probability": so_prob,
                        "p50_lead_demand": round(p50_lead, 2),
                        "p90_lead_demand": round(p90_lead, 2),
                    },
                }
            )

        # 2. Overstock / Over-order risk
        normal_target = max(float(row.moq), mu * (lead + 7) + safety_stock(sd, lead))
        if doc >= overstock_days_threshold and row.on_hand > float(row.moq):
            excess_ratio = min(1.0, (doc - overstock_days_threshold) / 60.0)
            score = round(45.0 + 45.0 * excess_ratio, 1)
            alerts.append(
                {
                    "sku_id": row.sku_id,
                    "location_id": row.location_id,
                    "risk_type": "OVERSTOCK",
                    "risk_score": score,
                    "severity": score_to_severity(score),
                    "evidence": {
                        "on_hand": int(row.on_hand),
                        "days_of_cover": doc,
                        "avg_daily_demand": round(mu, 2),
                        "threshold_days": overstock_days_threshold,
                    },
                }
            )
        elif row.max_recent_po_qty > max(3.0 * normal_target, 3.0 * float(row.moq)):
            score = 80.0
            alerts.append(
                {
                    "sku_id": row.sku_id,
                    "location_id": row.location_id,
                    "risk_type": "OVER_ORDER",
                    "risk_score": score,
                    "severity": score_to_severity(score),
                    "evidence": {
                        "recent_po_qty": int(row.max_recent_po_qty),
                        "normal_target_qty": round(normal_target, 1),
                        "moq": int(row.moq),
                    },
                }
            )

        # 3. Supplier risk
        late_rate = float(row.late_rate)
        overdue_cnt = int(row.overdue_pos)
        sup_score = (
            (35.0 if late_rate >= 0.20 else late_rate * 100.0)
            + (20.0 if float(row.lead_std) >= 2.0 else 0.0)
            + (15.0 if bool(row.is_single_source) else 0.0)
            + min(30.0, overdue_cnt * 15.0)
        )
        if sup_score >= 40.0:
            score = round(min(100.0, sup_score), 1)
            alerts.append(
                {
                    "sku_id": row.sku_id,
                    "location_id": row.location_id,
                    "risk_type": "SUPPLIER_RISK",
                    "risk_score": score,
                    "severity": score_to_severity(score),
                    "evidence": {
                        "supplier_id": row.supplier_id,
                        "late_rate": round(late_rate, 3),
                        "lead_std": round(float(row.lead_std), 2),
                        "is_single_source": bool(row.is_single_source),
                        "overdue_pos": overdue_cnt,
                    },
                }
            )

    cols = [
        "sku_id",
        "location_id",
        "risk_type",
        "risk_score",
        "severity",
        "evidence",
    ]
    if not alerts:
        return pd.DataFrame(columns=cols)
    return (
        pd.DataFrame(alerts)
        .sort_values("risk_score", ascending=False)
        .reset_index(drop=True)
    )