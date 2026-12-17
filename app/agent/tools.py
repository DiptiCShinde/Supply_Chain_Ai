"""Read-only database tools used by the LangGraph supply-chain agent."""

from sqlalchemy import func
from sqlalchemy.orm import Session

from app.models import (
    Forecast,
    InventorySnapshot,
    PurchaseOrder,
    RiskAlert,
    SkuSupplier,
    Supplier,
)


def get_inventory_snapshot(db: Session, sku_id: str, location_id: str) -> dict:
    """Read latest stock on hand and on order (never modifies inventory)."""
    snap = (
        db.query(InventorySnapshot)
        .filter(
            InventorySnapshot.sku_id == sku_id,
            InventorySnapshot.location_id == location_id,
        )
        .order_by(InventorySnapshot.date.desc())
        .first()
    )
    if not snap:
        return {"on_hand": 0, "on_order": 0, "stockout": False, "lost_units": 0}
    return {
        "on_hand": int(snap.on_hand),
        "on_order": int(snap.on_order),
        "stockout": bool(snap.stockout),
        "lost_units": int(snap.lost_units),
    }


def get_forecast_summary(db: Session, sku_id: str, location_id: str) -> dict:
    """Read average P10/P50/P90 daily demand forecast."""
    row = (
        db.query(
            func.avg(Forecast.p10),
            func.avg(Forecast.p50),
            func.avg(Forecast.p90),
        )
        .filter(Forecast.sku_id == sku_id, Forecast.location_id == location_id)
        .first()
    )
    if not row or row[1] is None:
        return {"avg_p10": 0.0, "avg_p50": 0.0, "avg_p90": 0.0}
    return {
        "avg_p10": round(float(row[0]), 2),
        "avg_p50": round(float(row[1]), 2),
        "avg_p90": round(float(row[2]), 2),
    }


def get_supplier_stats(db: Session, sku_id: str) -> dict:
    """Read primary supplier lead time, reliability, MOQ, and late rate."""
    link = (
        db.query(SkuSupplier)
        .filter(SkuSupplier.sku_id == sku_id, SkuSupplier.is_primary.is_(True))
        .first()
    )
    if not link:
        return {"supplier_id": "UNKNOWN", "avg_lead_days": 7, "moq": 10, "reliability": 0.9, "late_rate": 0.0}

    sup = db.query(Supplier).filter(Supplier.supplier_id == link.supplier_id).first()
    pos = db.query(PurchaseOrder).filter(PurchaseOrder.supplier_id == link.supplier_id).all()
    rec = [p for p in pos if p.received_date is not None]
    late = [p for p in rec if p.received_date > p.promised_date]
    return {
        "supplier_id": link.supplier_id,
        "avg_lead_days": int(sup.avg_lead_days) if sup else 7,
        "moq": int(sup.moq) if sup else 10,
        "reliability": float(sup.reliability) if sup else 0.9,
        "late_rate": round(len(late) / len(rec), 3) if rec else 0.0,
    }


def get_risk_evidence(db: Session, sku_id: str, location_id: str) -> list[dict]:
    """Read precomputed risk alerts and numeric evidence."""
    rows = (
        db.query(RiskAlert)
        .filter(RiskAlert.sku_id == sku_id, RiskAlert.location_id == location_id)
        .order_by(RiskAlert.risk_score.desc())
        .all()
    )
    return [
        {
            "risk_type": r.risk_type,
            "risk_score": float(r.risk_score),
            "severity": r.severity,
            "evidence": r.evidence,
        }
        for r in rows
    ]