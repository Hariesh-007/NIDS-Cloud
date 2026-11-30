from __future__ import annotations

import logging
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.config import settings
from backend.app.db.models import MobileDevice, SecurityAlert

logger = logging.getLogger(__name__)

SEVERITY_ORDER = {"LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}


class FCMNotificationService:
    def __init__(self) -> None:
        self._initialized = False
        self._available = False

    def _ensure_init(self) -> bool:
        if self._initialized:
            return self._available
        self._initialized = True

        cred_path = settings.firebase_credentials_path
        if not cred_path or not Path(cred_path).exists():
            logger.info("FCM disabled: FIREBASE_CREDENTIALS_PATH not configured or file missing.")
            self._available = False
            return False

        try:
            import firebase_admin
            from firebase_admin import credentials

            if not firebase_admin._apps:
                cred = credentials.Certificate(cred_path)
                firebase_admin.initialize_app(cred)
            self._available = True
            logger.info("Firebase Admin SDK initialized for push notifications.")
        except Exception as exc:
            logger.warning("Failed to initialize Firebase Admin SDK: %s", exc)
            self._available = False

        return self._available

    def should_notify(self, severity: str) -> bool:
        threshold = SEVERITY_ORDER.get(settings.fcm_min_severity.upper(), 3)
        current = SEVERITY_ORDER.get(severity.upper(), 0)
        return current >= threshold

    def notify_alert(self, db: Session, alert: SecurityAlert) -> dict:
        """Send an FCM push notification to all active Android devices for a high-risk alert."""
        if not self.should_notify(alert.severity):
            return {"sent": 0, "skipped": "below_threshold"}

        devices = db.scalars(
            select(MobileDevice).where(MobileDevice.is_active.is_(True))
        ).all()
        if not devices:
            return {"sent": 0, "skipped": "no_registered_devices"}

        if not self._ensure_init():
            return {"sent": 0, "skipped": "fcm_not_configured", "target_devices": len(devices)}

        from firebase_admin import messaging

        tokens = [d.device_token for d in devices]
        message = messaging.MulticastMessage(
            notification=messaging.Notification(
                title=f"[{alert.severity}] {alert.threat_category} Detected",
                body=f"Risk {alert.risk_score:.1f}/100 · {alert.recommended_action[:110]}",
            ),
            data={
                "alert_id": str(alert.id),
                "event_id": str(alert.event_id),
                "severity": alert.severity,
                "threat_category": alert.threat_category,
                "risk_score": str(alert.risk_score),
                "click_action": "FLUTTER_NOTIFICATION_CLICK",
            },
            android=messaging.AndroidConfig(
                priority="high",
                notification=messaging.AndroidNotification(
                    channel_id="nids_critical_alerts",
                    sound="default",
                    priority="max",
                ),
            ),
            tokens=tokens,
        )

        response = messaging.send_each_for_multicast(message)

        # Deactivate invalid/expired FCM tokens
        for idx, send_res in enumerate(response.responses):
            if not send_res.success and send_res.exception is not None:
                err_code = getattr(send_res.exception, "code", "")
                if "UNREGISTERED" in str(err_code) or "INVALID_ARGUMENT" in str(err_code):
                    devices[idx].is_active = False

        db.commit()
        return {
            "sent": response.success_count,
            "failed": response.failure_count,
        }


fcm_service = FCMNotificationService()