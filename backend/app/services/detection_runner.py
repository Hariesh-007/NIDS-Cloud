from __future__ import annotations
from backend.app.services.alert_engine import build_alert_for_event
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy.orm import Session
from backend.app.services.fcm_service import fcm_service
from backend.app.db.models import DetectionEvent, DetectionJob
from backend.app.db.session import SessionLocal
from backend.app.services.prediction_service import prediction_service
from backend.app.services.replay import replay_csv
from backend.app.services.validation import validate_dataframe


def _clean_record(record: dict[str, Any]) -> dict[str, Any]:
    cleaned = {}
    for k, v in record.items():
        if pd.isna(v):
            cleaned[str(k)] = None
        elif hasattr(v, "item"):
            cleaned[str(k)] = v.item()
        else:
            cleaned[str(k)] = v
    return cleaned


def persist_single_detection(
    db: Session,
    features: dict[str, Any],
    result: dict[str, Any],
    source_mode: str = "single",
    job_id: str | None = None,
    row_index: int | None = None,
    ground_truth_label: str | None = None,
) -> DetectionEvent:
    bin_det = result["binary_detection"]
    mul_det = result["multiclass_detection"]

    event = DetectionEvent(
        job_id=job_id,
        source_mode=source_mode,
        row_index=row_index,
        binary_prediction=bin_det["prediction"],
        binary_confidence=bin_det["confidence"],
        multiclass_prediction=mul_det["prediction"],
        multiclass_confidence=mul_det["confidence"],
        probabilities={
            "binary": bin_det["probabilities"],
            "multiclass": mul_det["probabilities"],
        },
        ground_truth_label=ground_truth_label,
        features=_clean_record(features),
    )
    db.add(event)
    db.commit()
    alert = build_alert_for_event(event)
    if alert is not None:
        db.add(alert)
        db.commit()
        db.refresh(alert)
        fcm_service.notify_alert(db, alert)
    return event
    


def run_batch_csv_job(job_id: str, csv_path: str | Path, label_column: str = "Label") -> None:
    """Background worker: validate CSV, run batch inference, persist events to PostgreSQL."""
    db = SessionLocal()
    try:
        job = db.get(DetectionJob, job_id)
        if not job:
            return

        job.status = "running"
        db.commit()

        df = pd.read_csv(csv_path, low_memory=False)
        # Strip accidental whitespace from CIC-IDS2017 headers
        df.columns = [str(c).strip() for c in df.columns]

        report = validate_dataframe(df, label_column=label_column)
        job.validation_report = report
        job.total_records = len(df)
        db.commit()

        ground_truths = (
            df[label_column].astype(str).tolist()
            if label_column in df.columns
            else [None] * len(df)
        )

        # Drop target columns before feeding features into prediction_service
        feature_df = df.drop(
            columns=[c for c in PredictionService_targets() if c in df.columns],
            errors="ignore",
        )

        predictions = prediction_service.predict_batch(feature_df, allow_extra_columns=False)

        attack_count = 0
        benign_count = 0
        events: list[DetectionEvent] = []

        for idx, (raw_row, pred, gt) in enumerate(
            zip(feature_df.to_dict(orient="records"), predictions, ground_truths)
        ):
            bin_det = pred["binary_detection"]
            mul_det = pred["multiclass_detection"]
            if bin_det["prediction"] == "ATTACK":
                attack_count += 1
            else:
                benign_count += 1

            events.append(
                DetectionEvent(
                    job_id=job.id,
                    source_mode="batch_csv",
                    row_index=idx,
                    binary_prediction=bin_det["prediction"],
                    binary_confidence=bin_det["confidence"],
                    multiclass_prediction=mul_det["prediction"],
                    multiclass_confidence=mul_det["confidence"],
                    probabilities={
                        "binary": bin_det["probabilities"],
                        "multiclass": mul_det["probabilities"],
                    },
                    ground_truth_label=gt,
                    features=_clean_record(raw_row),
                )
            )

        db.add_all(events)
        db.flush()  # Populates primary keys (event.id) for alert foreign keys

        alerts = [a for ev in events if (a := build_alert_for_event(ev)) is not None]
        if alerts:
            db.add_all(alerts)

        job.processed_records = len(events)
        job.attack_count = attack_count
        job.benign_count = benign_count
        job.status = "completed"
        job.completed_at = datetime.now(timezone.utc)
        db.commit()
        if alerts:
            top_alert = min(alerts, key=lambda a: (a.priority_rank, -a.risk_score))
            fcm_service.notify_alert(db, top_alert)

    except Exception as exc:
        db.rollback()
        job = db.get(DetectionJob, job_id)
        if job:
            job.status = "failed"
            job.error_message = str(exc)
            job.completed_at = datetime.now(timezone.utc)
            db.commit()
    finally:
        db.close()


def run_stream_replay_job(
    job_id: str,
    csv_path: str | Path,
    interval_seconds: float = 0.25,
    limit: int | None = None,
    label_column: str = "Label",
) -> None:
    """Background worker: replay rows sequentially through inference and persist each detection."""
    db = SessionLocal()
    try:
        job = db.get(DetectionJob, job_id)
        if not job:
            return

        job.status = "running"
        db.commit()

        attack_count = 0
        benign_count = 0
        processed = 0

        for idx, raw_event in enumerate(replay_csv(str(csv_path), interval_seconds=interval_seconds, limit=limit)):
            cleaned = {str(k).strip(): v for k, v in raw_event.items()}
            gt = str(cleaned.pop(label_column)) if label_column in cleaned and cleaned[label_column] is not None else None
            for target_col in PredictionService_targets():
                cleaned.pop(target_col, None)

            pred = prediction_service.predict_both(cleaned)
            bin_det = pred["binary_detection"]
            mul_det = pred["multiclass_detection"]

            if bin_det["prediction"] == "ATTACK":
                attack_count += 1
            else:
                benign_count += 1
            processed += 1

            event = DetectionEvent(
                job_id=job.id,
                source_mode="stream_replay",
                row_index=idx,
                binary_prediction=bin_det["prediction"],
                binary_confidence=bin_det["confidence"],
                multiclass_prediction=mul_det["prediction"],
                multiclass_confidence=mul_det["confidence"],
                probabilities={
                    "binary": bin_det["probabilities"],
                    "multiclass": mul_det["probabilities"],
                },
                ground_truth_label=gt,
                features=_clean_record(cleaned),
            )
            db.add(event)
            db.flush()
            alert = build_alert_for_event(event)
            if alert is not None:
                db.add(alert)
            job.processed_records = processed
            job.attack_count = attack_count
            job.benign_count = benign_count
            db.commit()

        job.total_records = processed
        job.status = "completed"
        job.completed_at = datetime.now(timezone.utc)
        db.commit()
        fcm_service.notify_alert(db, alert)

    except Exception as exc:
        db.rollback()
        job = db.get(DetectionJob, job_id)
        if job:
            job.status = "failed"
            job.error_message = str(exc)
            job.completed_at = datetime.now(timezone.utc)
            db.commit()
    finally:
        db.close()


def PredictionService_targets() -> set[str]:
    return set(prediction_service.TARGET_COLUMNS)