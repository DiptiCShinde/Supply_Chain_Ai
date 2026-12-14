"""Precision/recall evaluation vs injected anomalies and 28-day policy simulation."""

import numpy as np
import pandas as pd

from app.risk.engine import evaluate_risks


def evaluate_anomaly_detection(
    inventory_df: pd.DataFrame,
    sales_df: pd.DataFrame,
    suppliers_df: pd.DataFrame,
    sku_supplier_df: pd.DataFrame,
    pos_df: pd.DataFrame,
    injected_df: pd.DataFrame,
) -> dict[str, float]:
    """Measure precision & recall of OVER_ORDER / SUPPLIER_RISK flags vs injected truth."""
    if len(injected_df) == 0:
        return {"precision": 0.0, "recall": 0.0, "tp": 0, "fp": 0, "fn": 0}

    inj = injected_df.copy()
    inj["end_date"] = pd.to_datetime(inj["end_date"])
    sample_dates = sorted(inj["end_date"].unique())

    flagged_pairs: set[tuple[str, str]] = set()
    for d in sample_dates:
        alerts = evaluate_risks(
            inventory_df,
            sales_df,
            suppliers_df,
            sku_supplier_df,
            pos_df,
            as_of_date=d,
        )
        anom = alerts[alerts["risk_type"].isin(["OVER_ORDER", "SUPPLIER_RISK"])]
        for row in anom.itertuples(index=False):
            flagged_pairs.add((row.sku_id, row.location_id))

    truth_pairs = {(r.sku_id, r.location_id) for r in inj.itertuples(index=False)}
    tp = len(flagged_pairs & truth_pairs)
    fp = len(flagged_pairs - truth_pairs)
    fn = len(truth_pairs - flagged_pairs)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def _replay_policy(
    sales_28d: pd.DataFrame,
    products_df: pd.DataFrame,
    suppliers_df: pd.DataFrame,
    sku_supplier_df: pd.DataFrame,
    forecasts_df: pd.DataFrame | None,
    use_ml_policy: bool,
    seed: int = 42,
) -> dict[str, float]:
    """Replay 28 days of demand under baseline or ML quantile replenishment."""
    rng = np.random.default_rng(seed)
    prices = products_df.set_index("sku_id")["avg_price"].to_dict()
    sup_map = suppliers_df.set_index("supplier_id").to_dict("index")

    # Map primary and optional backup supplier
    prim_map = (
        sku_supplier_df[sku_supplier_df["is_primary"]]
        .set_index("sku_id")["supplier_id"]
        .to_dict()
    )
    backup_map = (
        sku_supplier_df[~sku_supplier_df["is_primary"]]
        .set_index("sku_id")["supplier_id"]
        .to_dict()
    )

    fc_map: dict[tuple[str, str, pd.Timestamp], tuple[float, float]] = {}
    if forecasts_df is not None and len(forecasts_df) > 0:
        fc = forecasts_df.copy()
        fc["date"] = pd.to_datetime(fc["date"])
        for r in fc.itertuples(index=False):
            fc_map[(r.sku_id, r.location_id, r.date)] = (float(r.p50), float(r.p90))

    stockout_days = 0
    total_sku_days = 0
    lost_units = 0
    holding_value = 0.0

    sales_sorted = sales_28d.sort_values(["sku_id", "location_id", "date"])
    for (sku, loc), grp in sales_sorted.groupby(["sku_id", "location_id"], sort=False):
        demand = grp["units"].to_numpy()
        dates = pd.to_datetime(grp["date"]).to_list()
        sup_id = prim_map.get(sku, "SUP_01")
        sup = sup_map[sup_id]

        # ML policy switches to backup if primary reliability < 0.85
        if use_ml_policy and sup["reliability"] < 0.85 and sku in backup_map:
            sup = sup_map[backup_map[sku]]

        lead_avg = float(sup["avg_lead_days"])
        moq = int(sup["moq"])
        unit_price = float(prices.get(sku, 5.0))
        mu_base = max(float(demand.mean()), 0.5)
        sd_base = float(demand.std()) if len(demand) > 1 else 0.5

        on_hand = int(np.ceil(mu_base * (lead_avg + 3)))
        on_order = 0
        arrivals: dict[int, int] = {}

        for t, d in enumerate(demand):
            arrived = arrivals.pop(t, 0)
            on_hand += arrived
            on_order -= arrived

            sold = min(on_hand, int(d))
            if int(d) > sold:
                stockout_days += 1
                lost_units += int(d) - sold
            on_hand -= sold
            total_sku_days += 1
            holding_value += on_hand * unit_price

            if use_ml_policy:
                p50, p90 = fc_map.get((sku, loc, dates[t]), (mu_base, mu_base + sd_base))
                rop = p50 * lead_avg + max(0.0, p90 - p50) * np.sqrt(lead_avg)
                target = rop + p50 * 7
            else:
                rop = mu_base * lead_avg + 1.0 * sd_base * np.sqrt(lead_avg)
                target = rop + mu_base * 7

            if (on_hand + on_order) <= rop:
                raw_qty = target - (on_hand + on_order)
                qty = int(np.ceil(raw_qty / moq) * moq) if raw_qty > 0 else 0
                if qty > 0:
                    lead = max(1, round(rng.normal(lead_avg, float(sup["lead_std"]))))
                    if rng.random() > float(sup["reliability"]):
                        lead += int(rng.integers(2, 6))
                    arrivals[t + lead] = arrivals.get(t + lead, 0) + qty
                    on_order += qty

    stockout_pct = (stockout_days / total_sku_days * 100.0) if total_sku_days else 0.0
    avg_inv_value = holding_value / 28.0
    return {
        "stockout_days": stockout_days,
        "stockout_pct": round(stockout_pct, 2),
        "lost_units": lost_units,
        "avg_inventory_value": round(avg_inv_value, 2),
    }


def simulate_policy_impact(
    sales_df: pd.DataFrame,
    products_df: pd.DataFrame,
    suppliers_df: pd.DataFrame,
    sku_supplier_df: pd.DataFrame,
    forecasts_df: pd.DataFrame | None = None,
) -> dict[str, dict[str, float]]:
    """Compare baseline fixed policy vs ML quantile policy over the last 28 days."""
    sales = sales_df.copy()
    sales["date"] = pd.to_datetime(sales["date"])
    cutoff = sales["date"].max() - pd.Timedelta(days=28)
    sales_28d = sales[sales["date"] > cutoff].copy()

    baseline = _replay_policy(
        sales_28d, products_df, suppliers_df, sku_supplier_df, None, use_ml_policy=False
    )
    ml_policy = _replay_policy(
        sales_28d,
        products_df,
        suppliers_df,
        sku_supplier_df,
        forecasts_df,
        use_ml_policy=True,
    )
    return {"baseline": baseline, "ml_policy": ml_policy}