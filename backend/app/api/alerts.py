from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import asc, desc, func, select
from sqlalchemy.orm import Session

from backend.app.db.models import DetectionEvent, SecurityAlert
from backend.app.db.session import get_db

router = APIRouter(prefix="/alerts", tags=["alerts"])


class AlertActionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    analyst: str = Field(..., min_length=2, max_length=120)
    notes: str | None = Field(default=None, max_length=1000)


class BulkAcknowledgeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    alert_ids: list[int] = Field(..., min_length=1, max_length=200)
    analyst: str = Field(..., min_length=2, max_length=120)
    notes: str | None = Field(default=None, max_length=1000)


def _serialize_alert(alert: SecurityAlert) -> dict:
    return {
        "id": alert.id,
        "event_id": alert.event_id,
        "job_id": alert.job_id,
        "threat_category": alert.threat_category,
        "severity": alert.severity,
        "priority_rank": alert.priority_rank,
        "risk_score": alert.risk_score,
        "score_breakdown": alert.score_breakdown,
        "recommended_action": alert.recommended_action,
        "status": alert.status,
        "acknowledged_by": alert.acknowledged_by,
        "acknowledged_at": alert.acknowledged_at,
        "resolved_at": alert.resolved_at,
        "analyst_notes": alert.analyst_notes,
        "created_at": alert.created_at,
        "updated_at": alert.updated_at,
    }


@router.get("/summary", tags=["alerts"])
def alert_summary(db: Session = Depends(get_db)):
    """Aggregated counts by status and severity for SOC triage overview."""
    status_rows = db.execute(
        select(SecurityAlert.status, func.count(SecurityAlert.id)).group_by(SecurityAlert.status)
    ).all()
    severity_rows = db.execute(
        select(SecurityAlert.severity, func.count(SecurityAlert.id))
        .where(SecurityAlert.status == "open")
        .group_by(SecurityAlert.severity)
    ).all()

    by_status = {status: count for status, count in status_rows}
    open_by_severity = {sev: count for sev, count in severity_rows}

    return {
        "total_alerts": sum(by_status.values()),
        "by_status": {
            "open": by_status.get("open", 0),
            "acknowledged": by_status.get("acknowledged", 0),
            "resolved": by_status.get("resolved", 0),
            "false_positive": by_status.get("false_positive", 0),
        },
        "open_by_severity": {
            "CRITICAL": open_by_severity.get("CRITICAL", 0),
            "HIGH": open_by_severity.get("HIGH", 0),
            "MEDIUM": open_by_severity.get("MEDIUM", 0),
            "LOW": open_by_severity.get("LOW", 0),
        },
    }


@router.get("/priority-queue", tags=["alerts"])
def get_priority_queue(
    severity: Literal["CRITICAL", "HIGH", "MEDIUM", "LOW"] | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
):
    """Return active (open) alerts ordered strictly by priority_rank ASC, risk_score DESC."""
    stmt = (
        select(SecurityAlert)
        .where(SecurityAlert.status == "open")
        .order_by(
            asc(SecurityAlert.priority_rank),
            desc(SecurityAlert.risk_score),
            desc(SecurityAlert.created_at),
        )
        .limit(limit)
    )
    if severity:
        stmt = stmt.where(SecurityAlert.severity == severity)

    alerts = db.scalars(stmt).all()
    return {
        "count": len(alerts),
        "queue": [_serialize_alert(a) for a in alerts],
    }


@router.get("/history", tags=["alerts"])
def get_alert_history(
    status: Literal["open", "acknowledged", "resolved", "false_positive"] | None = Query(default=None),
    severity: Literal["CRITICAL", "HIGH", "MEDIUM", "LOW"] | None = Query(default=None),
    threat_category: str | None = Query(default=None),
    job_id: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
):
    """Filterable alert history across all lifecycle states."""
    stmt = (
        select(SecurityAlert)
        .order_by(desc(SecurityAlert.created_at), desc(SecurityAlert.id))
        .limit(limit)
        .offset(offset)
    )
    if status:
        stmt = stmt.where(SecurityAlert.status == status)
    if severity:
        stmt = stmt.where(SecurityAlert.severity == severity)
    if threat_category:
        stmt = stmt.where(SecurityAlert.threat_category == threat_category)
    if job_id:
        stmt = stmt.where(SecurityAlert.job_id == job_id)

    alerts = db.scalars(stmt).all()
    return {
        "count": len(alerts),
        "items": [_serialize_alert(a) for a in alerts],
    }


@router.get("/{alert_id}", tags=["alerts"])
def get_alert_detail(alert_id: int, db: Session = Depends(get_db)):
    """Fetch full alert details including underlying flow features and model probabilities."""
    alert = db.get(SecurityAlert, alert_id)
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found.")

    event = db.get(DetectionEvent, alert.event_id)
    payload = _serialize_alert(alert)
    if event:
        payload["detection_event"] = {
            "source_mode": event.source_mode,
            "row_index": event.row_index,
            "binary_prediction": event.binary_prediction,
            "binary_confidence": event.binary_confidence,
            "multiclass_prediction": event.multiclass_prediction,
            "multiclass_confidence": event.multiclass_confidence,
            "probabilities": event.probabilities,
            "ground_truth_label": event.ground_truth_label,
            "features": event.features,
        }
    return payload


@router.post("/{alert_id}/acknowledge", tags=["alerts"])
def acknowledge_alert(alert_id: int, body: AlertActionRequest, db: Session = Depends(get_db)):
    alert = db.get(SecurityAlert, alert_id)
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found.")
    if alert.status in ("resolved", "false_positive"):
        raise HTTPException(status_code=409, detail=f"Cannot acknowledge alert in '{alert.status}' state.")

    now = datetime.now(timezone.utc)
    alert.status = "acknowledged"
    alert.acknowledged_by = body.analyst
    alert.acknowledged_at = now
    if body.notes:
        alert.analyst_notes = body.notes
    db.commit()
    db.refresh(alert)
    return _serialize_alert(alert)


@router.post("/acknowledge/bulk", tags=["alerts"])
def bulk_acknowledge_alerts(body: BulkAcknowledgeRequest, db: Session = Depends(get_db)):
    alerts = db.scalars(
        select(SecurityAlert).where(
            SecurityAlert.id.in_(body.alert_ids),
            SecurityAlert.status == "open",
        )
    ).all()

    now = datetime.now(timezone.utc)
    for alert in alerts:
        alert.status = "acknowledged"
        alert.acknowledged_by = body.analyst
        alert.acknowledged_at = now
        if body.notes:
            alert.analyst_notes = body.notes

    db.commit()
    return {
        "acknowledged_count": len(alerts),
        "acknowledged_ids": [a.id for a in alerts],
    }


@router.post("/{alert_id}/resolve", tags=["alerts"])
def resolve_alert(
    alert_id: int,
    body: AlertActionRequest,
    resolution: Literal["resolved", "false_positive"] = Query(default="resolved"),
    db: Session = Depends(get_db),
):
    alert = db.get(SecurityAlert, alert_id)
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found.")

    now = datetime.now(timezone.utc)
    if alert.acknowledged_at is None:
        alert.acknowledged_by = body.analyst
        alert.acknowledged_at = now
    alert.status = resolution
    alert.resolved_at = now
    if body.notes:
        alert.analyst_notes = body.notes
    db.commit()
    db.refresh(alert)
    return _serialize_alert(alert)

from backend.app.db.models import MobileDevice
from backend.app.services.fcm_service import fcm_service


class DeviceRegisterRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    device_token: str = Field(..., min_length=10, max_length=512)
    analyst_name: str = Field(..., min_length=2, max_length=120)
    platform: str = Field(default="android", max_length=32)


@router.post("/devices/register", tags=["mobile"])
def register_mobile_device(body: DeviceRegisterRequest, db: Session = Depends(get_db)):
    existing = db.scalar(
        select(MobileDevice).where(MobileDevice.device_token == body.device_token)
    )
    if existing:
        existing.analyst_name = body.analyst_name
        existing.platform = body.platform
        existing.is_active = True
        db.commit()
        db.refresh(existing)
        return {"id": existing.id, "status": "updated", "analyst_name": existing.analyst_name}

    device = MobileDevice(
        device_token=body.device_token,
        analyst_name=body.analyst_name,
        platform=body.platform,
        is_active=True,
    )
    db.add(device)
    db.commit()
    db.refresh(device)
    return {"id": device.id, "status": "registered", "analyst_name": device.analyst_name}


@router.post("/{alert_id}/notify", tags=["mobile"])
def trigger_alert_push(alert_id: int, db: Session = Depends(get_db)):
    """Manually dispatch or re-test an FCM push notification for a specific alert."""
    alert = db.get(SecurityAlert, alert_id)
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found.")
    result = fcm_service.notify_alert(db, alert)
    return {"alert_id": alert_id, "push_result": result}