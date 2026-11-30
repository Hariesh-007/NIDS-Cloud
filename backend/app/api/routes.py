from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from backend.app.config import settings
from backend.app.db.models import DetectionEvent, DetectionJob
from backend.app.db.session import get_db
from backend.app.api.alerts import router as alerts_router
from backend.app.services.prediction_service import prediction_service
from backend.app.services.detection_runner import (
    persist_single_detection,
    run_batch_csv_job,
    run_stream_replay_job,
)

router = APIRouter()
UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


# -------------------------------
# Request schemas
# -------------------------------

class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    features: dict[str, Any]
    persist: bool = True


class ReplayRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    csv_path: str = "data/sample_network_traffic.csv"
    interval_seconds: float = Field(default=0.25, ge=0.0, le=10.0)
    limit: int | None = Field(default=25, ge=1, le=5000)
    label_column: str = "Label"


# -------------------------------
# System & schema inspection
# -------------------------------

@router.get("/system/info", tags=["system"])
def system_info():
    return {
        "application": settings.app_name,
        "environment": settings.app_env,
        "cloud_target": "AWS ap-south-2 (Hyderabad)",
        "detection_modes": ["single_flow", "dataset_batch", "csv_stream_replay"],
        "phase": 3,
    }


@router.get("/models/schema", tags=["detection"])
def model_schema():
    """Return exact required feature names so clients can construct valid payloads."""
    prediction_service.initialize()
    return {
        model_name: {
            "target": artifact["target"],
            "feature_count": len(artifact["feature_names"]),
            "feature_names": artifact["feature_names"],
        }
        for model_name, artifact in prediction_service.models.items()
    }


# -------------------------------
# Single-flow inference
# -------------------------------

@router.post("/predict/single", tags=["detection"])
def predict_single(request: PredictionRequest, db: Session = Depends(get_db)):
    try:
        result = prediction_service.predict_both(request.features)

        if request.persist:
            event = persist_single_detection(
                db=db,
                features=request.features,
                result=result,
                source_mode="single",
            )
            result["event_id"] = event.id

        return result

    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction service failed: {exc}") from exc


# -------------------------------
# Async CSV batch prediction + validation
# -------------------------------

@router.post("/predict/batch", status_code=202, tags=["detection"])
async def predict_batch_csv(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    label_column: str = Form("Label"),
    db: Session = Depends(get_db),
):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=422, detail="Only .csv files are supported.")

    content = await file.read()
    max_bytes = settings.max_upload_mb * 1024 * 1024
    if len(content) > max_bytes:
        raise HTTPException(status_code=413, detail=f"File exceeds {settings.max_upload_mb} MB limit.")

    job_id = str(uuid.uuid4())
    saved_path = UPLOAD_DIR / f"{job_id}_{Path(file.filename).name}"
    saved_path.write_bytes(content)

    job = DetectionJob(
        id=job_id,
        job_type="batch_csv",
        status="pending",
        source_filename=file.filename,
    )
    db.add(job)
    db.commit()

    background_tasks.add_task(run_batch_csv_job, job_id, saved_path, label_column)

    return {
        "job_id": job_id,
        "status": "pending",
        "filename": file.filename,
        "poll_url": f"/api/v1/jobs/{job_id}",
    }


# -------------------------------
# Async simulated traffic replay through inference
# -------------------------------

@router.post("/replay/start", status_code=202, tags=["replay"])
def start_replay(
    request: ReplayRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    target_path = Path(request.csv_path)
    if not target_path.exists() or not target_path.is_file():
        raise HTTPException(status_code=404, detail=f"CSV file not found: {request.csv_path}")

    job_id = str(uuid.uuid4())
    job = DetectionJob(
        id=job_id,
        job_type="stream_replay",
        status="pending",
        source_filename=target_path.name,
    )
    db.add(job)
    db.commit()

    background_tasks.add_task(
        run_stream_replay_job,
        job_id,
        target_path,
        request.interval_seconds,
        request.limit,
        request.label_column,
    )

    return {
        "job_id": job_id,
        "status": "pending",
        "source": str(target_path),
        "poll_url": f"/api/v1/jobs/{job_id}",
    }


# -------------------------------
# Job & detection persistence queries
# -------------------------------

@router.get("/jobs/{job_id}", tags=["jobs"])
def get_job(job_id: str, db: Session = Depends(get_db)):
    job = db.get(DetectionJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")

    return {
        "job_id": job.id,
        "job_type": job.job_type,
        "status": job.status,
        "source_filename": job.source_filename,
        "total_records": job.total_records,
        "processed_records": job.processed_records,
        "attack_count": job.attack_count,
        "benign_count": job.benign_count,
        "validation_report": job.validation_report,
        "error_message": job.error_message,
        "created_at": job.created_at,
        "completed_at": job.completed_at,
    }


@router.get("/detections", tags=["detections"])
def list_detections(
    job_id: str | None = Query(default=None),
    binary_prediction: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
):
    stmt = select(DetectionEvent).order_by(desc(DetectionEvent.id)).limit(limit).offset(offset)
    if job_id:
        stmt = stmt.where(DetectionEvent.job_id == job_id)
    if binary_prediction:
        stmt = stmt.where(DetectionEvent.binary_prediction == binary_prediction.upper())

    rows = db.scalars(stmt).all()
    return {
        "count": len(rows),
        "items": [
            {
                "id": r.id,
                "job_id": r.job_id,
                "source_mode": r.source_mode,
                "row_index": r.row_index,
                "binary_prediction": r.binary_prediction,
                "binary_confidence": r.binary_confidence,
                "multiclass_prediction": r.multiclass_prediction,
                "multiclass_confidence": r.multiclass_confidence,
                "probabilities": r.probabilities,
                "ground_truth_label": r.ground_truth_label,
                "created_at": r.created_at,
            }
            for r in rows
        ],
    }
from sqlalchemy import func
from backend.app.db.models import SecurityAlert

@router.get("/metrics/overview", tags=["system"])
def metrics_overview(db: Session = Depends(get_db)):
    total_events = db.scalar(select(func.count(DetectionEvent.id))) or 0
    attack_events = (
        db.scalar(
            select(func.count(DetectionEvent.id)).where(
                DetectionEvent.binary_prediction == "ATTACK"
            )
        )
        or 0
    )
    benign_events = total_events - attack_events

    category_rows = db.execute(
        select(
            DetectionEvent.multiclass_prediction,
            func.count(DetectionEvent.id),
        ).group_by(DetectionEvent.multiclass_prediction)
    ).all()

    severity_rows = db.execute(
        select(SecurityAlert.severity, func.count(SecurityAlert.id)).group_by(
            SecurityAlert.severity
        )
    ).all()

    recent_jobs = db.scalars(
        select(DetectionJob).order_by(desc(DetectionJob.created_at)).limit(8)
    ).all()

    return {
        "total_events": total_events,
        "attack_events": attack_events,
        "benign_events": benign_events,
        "attack_rate_pct": round((attack_events / total_events) * 100, 2) if total_events else 0.0,
        "category_breakdown": [
            {"category": cat, "count": cnt}
            for cat, cnt in sorted(category_rows, key=lambda x: x[1], reverse=True)
        ],
        "severity_breakdown": {sev: cnt for sev, cnt in severity_rows},
        "recent_jobs": [
            {
                "job_id": j.id,
                "job_type": j.job_type,
                "status": j.status,
                "source_filename": j.source_filename,
                "processed_records": j.processed_records,
                "total_records": j.total_records,
                "attack_count": j.attack_count,
                "benign_count": j.benign_count,
                "created_at": j.created_at,
            }
            for j in recent_jobs
        ],
    }

router.include_router(alerts_router)