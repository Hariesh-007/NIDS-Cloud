from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.db.session import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class DetectionJob(Base):
    __tablename__ = "detection_jobs"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    job_type: Mapped[str] = mapped_column(String(32), nullable=False)  # batch_csv | stream_replay | single
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="pending")  # pending | running | completed | failed
    source_filename: Mapped[str | None] = mapped_column(String(255), nullable=True)
    total_records: Mapped[int] = mapped_column(Integer, default=0)
    processed_records: Mapped[int] = mapped_column(Integer, default=0)
    attack_count: Mapped[int] = mapped_column(Integer, default=0)
    benign_count: Mapped[int] = mapped_column(Integer, default=0)
    validation_report: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    events: Mapped[list[DetectionEvent]] = relationship(
        back_populates="job", cascade="all, delete-orphan"
    )


class DetectionEvent(Base):
    __tablename__ = "detection_events"
    __table_args__ = (
        Index("ix_detection_events_created_at", "created_at"),
        Index("ix_detection_events_binary_prediction", "binary_prediction"),
    )
    # Add inside DetectionEvent in backend/app/db/models.py:
    alert: Mapped[SecurityAlert | None] = relationship(
        back_populates="event", uselist=False, cascade="all, delete-orphan"
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("detection_jobs.id", ondelete="CASCADE"), nullable=True, index=True
    )
    source_mode: Mapped[str] = mapped_column(String(32), nullable=False)  # single | batch_csv | stream_replay
    row_index: Mapped[int | None] = mapped_column(Integer, nullable=True)

    binary_prediction: Mapped[str] = mapped_column(String(32), nullable=False)
    binary_confidence: Mapped[float] = mapped_column(Float, nullable=False)
    multiclass_prediction: Mapped[str] = mapped_column(String(64), nullable=False)
    multiclass_confidence: Mapped[float] = mapped_column(Float, nullable=False)
    probabilities: Mapped[dict] = mapped_column(JSONB, nullable=False)

    ground_truth_label: Mapped[str | None] = mapped_column(String(64), nullable=True)
    features: Mapped[dict] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    job: Mapped[DetectionJob | None] = relationship(back_populates="events")
# Append to backend/app/db/models.py:
class SecurityAlert(Base):
    __tablename__ = "security_alerts"
    __table_args__ = (
        Index("ix_security_alerts_status_priority", "status", "priority_rank", "risk_score"),
        Index("ix_security_alerts_severity", "severity"),
        Index("ix_security_alerts_created_at", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("detection_events.id", ondelete="CASCADE"), unique=True, nullable=False
    )
    job_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("detection_jobs.id", ondelete="SET NULL"), nullable=True, index=True
    )

    threat_category: Mapped[str] = mapped_column(String(64), nullable=False)
    severity: Mapped[str] = mapped_column(String(16), nullable=False)  # LOW | MEDIUM | HIGH | CRITICAL
    priority_rank: Mapped[int] = mapped_column(Integer, nullable=False)  # 1 (highest) to 4 (lowest)
    risk_score: Mapped[float] = mapped_column(Float, nullable=False)  # 0.0 to 100.0
    score_breakdown: Mapped[dict] = mapped_column(JSONB, nullable=False)
    recommended_action: Mapped[str] = mapped_column(String(255), nullable=False)

    # Lifecycle & Acknowledgement
    status: Mapped[str] = mapped_column(
        String(24), nullable=False, default="open"
    )  # open | acknowledged | resolved | false_positive
    acknowledged_by: Mapped[str | None] = mapped_column(String(120), nullable=True)
    acknowledged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    analyst_notes: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)

    event: Mapped[DetectionEvent] = relationship(back_populates="alert")
    
class MobileDevice(Base):
    __tablename__ = "mobile_devices"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    device_token: Mapped[str] = mapped_column(String(512), unique=True, nullable=False, index=True)
    analyst_name: Mapped[str] = mapped_column(String(120), nullable=False)
    platform: Mapped[str] = mapped_column(String(32), nullable=False, default="android")
    is_active: Mapped[bool] = mapped_column(default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    last_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)