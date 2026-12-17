"""Agent recommendation drafting and human approval queue endpoints."""

import datetime as dt

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.agent.graph import run_recommendation_graph
from app.agent.guardrails import MAX_ORDER_QTY
from app.auth import require_api_key
from app.db import get_db
from app.models import AuditLog, Recommendation

router = APIRouter(tags=["agent"])
DB_DEP = Depends(get_db)
API_KEY_DEP = Depends(require_api_key)

class DraftRequest(BaseModel):
    sku_id: str
    location_id: str
    note: str = ""


class EditRequest(BaseModel):
    recommended_qty: int = Field(ge=0, le=MAX_ORDER_QTY)
    supplier_id: str | None = None
    reviewer: str = "manager"


class ReviewRequest(BaseModel):
    reviewer: str = "manager"
    comment: str = ""


def _serialize_rec(r: Recommendation) -> dict:
    return {
        "rec_id": r.rec_id,
        "sku_id": r.sku_id,
        "location_id": r.location_id,
        "supplier_id": r.supplier_id,
        "action_type": r.action_type,
        "recommended_qty": r.recommended_qty,
        "reason": r.reason,
        "citations": r.citations,
        "evidence": r.evidence,
        "status": r.status,
    }


@router.post("/agent/draft")
def create_agent_draft(
    body: DraftRequest,
    _: str = API_KEY_DEP,
    db: Session = DB_DEP,
):
    rec = run_recommendation_graph(db, body.sku_id, body.location_id, body.note)
    return _serialize_rec(rec)


@router.get("/recommendations")
def list_recommendations(status: str | None = None, db: Session = Depends(get_db)):
    q = db.query(Recommendation)
    if status:
        q = q.filter(Recommendation.status == status.upper())
    rows = q.order_by(Recommendation.rec_id.desc()).limit(100).all()
    return [_serialize_rec(r) for r in rows]


@router.post("/recommendations/{rec_id}/approve")
def approve_recommendation(
    rec_id: int,
    body: ReviewRequest,
    _: str = API_KEY_DEP,
    db: Session = DB_DEP,
):
    rec = db.query(Recommendation).filter(Recommendation.rec_id == rec_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Recommendation not found")
    rec.status = "APPROVED"
    rec.reviewed_by = body.reviewer
    rec.reviewed_at = dt.datetime.now(dt.UTC)
    db.add(
        AuditLog(
            rec_id=rec_id,
            action="APPROVED",
            actor=body.reviewer,
            details={"comment": body.comment},
        )
    )
    db.commit()
    return _serialize_rec(rec)


@router.post("/recommendations/{rec_id}/reject")
def reject_recommendation(
    rec_id: int,
    body: ReviewRequest,
    _: str = API_KEY_DEP,
    db: Session = DB_DEP,
):
    rec = db.query(Recommendation).filter(Recommendation.rec_id == rec_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Recommendation not found")
    rec.status = "REJECTED"
    rec.reviewed_by = body.reviewer
    rec.reviewed_at = dt.datetime.now(dt.UTC)
    db.add(
        AuditLog(
            rec_id=rec_id,
            action="REJECTED",
            actor=body.reviewer,
            details={"comment": body.comment},
        )
    )
    db.commit()
    return _serialize_rec(rec)


@router.patch("/recommendations/{rec_id}/edit")
def edit_recommendation(
    rec_id: int,
    body: EditRequest,
    _: str = API_KEY_DEP,
    db: Session = DB_DEP,
):
    rec = db.query(Recommendation).filter(Recommendation.rec_id == rec_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Recommendation not found")
    rec.recommended_qty = body.recommended_qty
    if body.supplier_id:
        rec.supplier_id = body.supplier_id
    rec.status = "EDITED"
    rec.reviewed_by = body.reviewer
    rec.reviewed_at = dt.datetime.now(dt.UTC)
    db.add(
        AuditLog(
            rec_id=rec_id,
            action="EDITED",
            actor=body.reviewer,
            details={"recommended_qty": body.recommended_qty},
        )
    )
    db.commit()
    return _serialize_rec(rec)


@router.get("/audit-logs")
def list_audit_logs(db: Session = DB_DEP):
    rows = db.query(AuditLog).order_by(AuditLog.id.desc()).limit(100).all()
    return [
        {
            "id": r.id,
            "rec_id": r.rec_id,
            "action": r.action,
            "actor": r.actor,
            "details": r.details,
        }
        for r in rows
    ]