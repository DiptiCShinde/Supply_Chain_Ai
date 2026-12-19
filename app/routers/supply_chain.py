"""Core REST API endpoints for SKUs, inventory, forecasts, risks, and suppliers."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.auth import require_api_key
from app.cache import cache_clear, cache_get, cache_set
from app.db import get_db
from app.models import (
    AuditLog,
    Forecast,
    InventorySnapshot,
    Product,
    PurchaseOrder,
    Recommendation,
    RiskAlert,
    Supplier,
)

DB_DEP=Depends(get_db)
router = APIRouter(tags=["supply-chain"])
DbSession = Annotated[Session, DB_DEP]


@router.get("/skus")
def list_skus(
    db: DbSession,
    category: str | None = None,
    limit: int = Query(default=100, ge=1, le=500),
):
    key = f"skus:{category}:{limit}"
    if cached := cache_get(key):
        return cached
    query = db.query(Product)
    if category:
        query = query.filter(Product.category == category)
    rows = query.order_by(Product.sku_id).limit(limit).all()
    data = [
        {
            "sku_id": r.sku_id,
            "category": r.category,
            "dept": r.dept,
            "avg_price": r.avg_price,
        }
        for r in rows
    ]
    cache_set(key, data)
    return data


@router.get("/inventory")
def list_inventory(
    db: DbSession,
    location_id: str | None = None,
    stockout_only: bool = False,
    limit: int = Query(default=100, ge=1, le=500),
):
    key = f"inventory:{location_id}:{stockout_only}:{limit}"
    if cached := cache_get(key):
        return cached
    latest_date = db.query(func.max(InventorySnapshot.date)).scalar()
    if latest_date is None:
        return []
    query = db.query(InventorySnapshot).filter(
        InventorySnapshot.date == latest_date
    )
    if location_id:
        query = query.filter(InventorySnapshot.location_id == location_id)
    if stockout_only:
        query = query.filter(InventorySnapshot.stockout.is_(True))
    rows = query.order_by(InventorySnapshot.on_hand).limit(limit).all()
    data = [
        {
            "sku_id": r.sku_id,
            "location_id": r.location_id,
            "date": r.date.isoformat(),
            "on_hand": r.on_hand,
            "on_order": r.on_order,
            "stockout": r.stockout,
            "lost_units": r.lost_units,
        }
        for r in rows
    ]
    cache_set(key, data)
    return data


@router.get("/forecasts/{sku_id}")
def get_sku_forecast(
    sku_id: str,
    db: DbSession,
    location_id: str | None = None,
):
    key = f"forecast:{sku_id}:{location_id}"
    if cached := cache_get(key):
        return cached
    query = db.query(Forecast).filter(Forecast.sku_id == sku_id)
    if location_id:
        query = query.filter(Forecast.location_id == location_id)
    rows = query.order_by(Forecast.date).all()
    if not rows:
        raise HTTPException(status_code=404, detail=f"Forecast not found for {sku_id}")
    data = [
        {
            "sku_id": r.sku_id,
            "location_id": r.location_id,
            "date": r.date.isoformat(),
            "units": r.units,
            "p10": r.p10,
            "p50": r.p50,
            "p90": r.p90,
        }
        for r in rows
    ]
    cache_set(key, data)
    return data


@router.get("/risks")
def list_risks(
    db: DbSession,
    severity: str | None = None,
    risk_type: str | None = None,
    limit: int = Query(default=100, ge=1, le=500),
):
    key = f"risks:{severity}:{risk_type}:{limit}"
    if cached := cache_get(key):
        return cached
    query = db.query(RiskAlert)
    if severity:
        query = query.filter(RiskAlert.severity == severity.upper())
    if risk_type:
        query = query.filter(RiskAlert.risk_type == risk_type.upper())
    rows = query.order_by(RiskAlert.risk_score.desc()).limit(limit).all()
    data = [
        {
            "sku_id": r.sku_id,
            "location_id": r.location_id,
            "risk_type": r.risk_type,
            "risk_score": r.risk_score,
            "severity": r.severity,
            "evidence": r.evidence,
        }
        for r in rows
    ]
    cache_set(key, data)
    return data


@router.get("/suppliers/{supplier_id}/performance")
def get_supplier_performance(supplier_id: str, db: DbSession):
    key = f"supplier:{supplier_id}"
    if cached := cache_get(key):
        return cached
    sup = db.query(Supplier).filter(Supplier.supplier_id == supplier_id).first()
    if sup is None:
        raise HTTPException(
            status_code=404, detail=f"Supplier {supplier_id} not found"
        )
    pos = db.query(PurchaseOrder).filter(PurchaseOrder.supplier_id == supplier_id).all()
    received = [p for p in pos if p.received_date is not None]
    late = [p for p in received if p.received_date > p.promised_date]
    overdue = [p for p in pos if p.received_date is None]
    data = {
        "supplier_id": sup.supplier_id,
        "name": sup.name,
        "avg_lead_days": sup.avg_lead_days,
        "lead_std": sup.lead_std,
        "reliability": sup.reliability,
        "moq": sup.moq,
        "total_pos": len(pos),
        "received_pos": len(received),
        "late_rate": round(len(late) / len(received), 4) if received else 0.0,
        "open_pos": len(overdue),
    }
    cache_set(key, data)
    return data


@router.post("/cache/clear")
def clear_api_cache(_: str = Depends(require_api_key)):
    cache_clear()
    return {"status": "cleared"}

@router.get("/dashboard/summary")
def dashboard_summary(db: Session = DB_DEP):
    return {
        "total_skus": db.query(Product).count(),
        "total_risks": db.query(RiskAlert).count(),
        "high_risks": db.query(RiskAlert).filter(RiskAlert.severity == "HIGH").count(),
        "pending_approvals": db.query(Recommendation)
        .filter(Recommendation.status == "PENDING_APPROVAL")
        .count(),
        "audit_events": db.query(AuditLog).count(),
    }