from __future__ import annotations

from typing import Any

from backend.app.db.models import DetectionEvent, SecurityAlert

# Base impact weights (0–60 pts) calibrated to CIC-IDS2017 attack classes
CATEGORY_BASE_WEIGHTS: dict[str, float] = {
    "Infiltration": 60.0,
    "Heartbleed": 60.0,
    "Bot": 56.0,
    "Web Attack - Sql Injection": 55.0,
    "DDoS": 50.0,
    "DoS GoldenEye": 46.0,
    "DoS Hulk": 46.0,
    "DoS Slowhttptest": 42.0,
    "DoS slowloris": 42.0,
    "Web Attack - XSS": 40.0,
    "Web Attack - Brute Force": 38.0,
    "SSH-Patator": 36.0,
    "FTP-Patator": 35.0,
    "PortScan": 24.0,
    "BENIGN": 0.0,
}

RECOMMENDED_ACTIONS: dict[str, str] = {
    "Infiltration": "Isolate affected internal host immediately; inspect lateral movement and outbound C2 sessions.",
    "Heartbleed": "Terminate vulnerable TLS session, rotate server private keys/certificates, and patch OpenSSL.",
    "Bot": "Block C2 destination IP/domain at perimeter firewall and quarantine host for malware forensics.",
    "Web Attack - Sql Injection": "Block source IP at WAF, audit database query logs, and inspect parameterized endpoints.",
    "DDoS": "Enable upstream rate-limiting/blackhole filtering and verify load balancer health.",
    "DoS GoldenEye": "Apply HTTP connection timeout tightening and rate-limit offending source IP.",
    "DoS Hulk": "Enable WAF request-flood mitigation and block anomalous User-Agent/IP bursts.",
    "DoS Slowhttptest": "Enforce strict minimum request body/header read rates on reverse proxy.",
    "DoS slowloris": "Limit concurrent connections per source IP and reduce keep-alive timeouts.",
    "Web Attack - XSS": "Sanitize offending input vector at WAF and audit session cookie HttpOnly flags.",
    "Web Attack - Brute Force": "Enforce temporary IP lockout and check targeted accounts for credential stuffing.",
    "SSH-Patator": "Block source IP via security group/fail2ban and enforce key-only SSH authentication.",
    "FTP-Patator": "Block source IP and disable plaintext FTP in favor of SFTP.",
    "PortScan": "Log reconnaissance source, verify firewall drop rules, and monitor for follow-up exploitation.",
}

SEVERITY_PRIORITY_MAP: dict[str, int] = {
    "CRITICAL": 1,
    "HIGH": 2,
    "MEDIUM": 3,
    "LOW": 4,
}


def compute_risk_assessment(
    binary_prediction: str,
    binary_confidence: float,
    multiclass_prediction: str,
    multiclass_confidence: float,
    probabilities: dict[str, Any],
) -> dict[str, Any] | None:
    """
    Evaluate a detection event and return a risk assessment dict if an alert is warranted,
    or None if the flow is clean BENIGN traffic.
    """
    bin_probs = probabilities.get("binary", {})
    attack_prob = float(bin_probs.get("1", bin_probs.get("ATTACK", 0.0)))

    is_binary_attack = binary_prediction.upper() == "ATTACK"
    is_multiclass_attack = multiclass_prediction.upper() != "BENIGN"

    # Clean benign traffic with low attack probability does not generate an alert
    if not is_binary_attack and not is_multiclass_attack and attack_prob < 0.35:
        return None

    # Resolve effective threat label
    if is_multiclass_attack:
        threat_category = multiclass_prediction
    else:
        # Binary flagged ATTACK while multiclass leaned BENIGN -> pick highest non-BENIGN class
        multi_probs = probabilities.get("multiclass", {})
        non_benign = {k: float(v) for k, v in multi_probs.items() if k.upper() != "BENIGN"}
        if non_benign and max(non_benign.values()) > 0.05:
            threat_category = max(non_benign, key=non_benign.get)
        else:
            threat_category = "Unclassified Anomaly"

    base_weight = CATEGORY_BASE_WEIGHTS.get(threat_category, 34.0)

    # Confidence component (0–30 pts): weighted blend of binary attack prob & multiclass confidence
    effective_conf = (0.6 * attack_prob) + (0.4 * float(multiclass_confidence))
    confidence_points = round(effective_conf * 30.0, 2)

    # Consensus bonus (0–10 pts): both classifiers agree this is malicious
    consensus_points = 10.0 if (is_binary_attack and is_multiclass_attack) else 3.0

    raw_score = min(100.0, round(base_weight + confidence_points + consensus_points, 2))

    if raw_score >= 82.0:
        severity = "CRITICAL"
    elif raw_score >= 65.0:
        severity = "HIGH"
    elif raw_score >= 45.0:
        severity = "MEDIUM"
    else:
        severity = "LOW"

    return {
        "threat_category": threat_category,
        "severity": severity,
        "priority_rank": SEVERITY_PRIORITY_MAP[severity],
        "risk_score": raw_score,
        "score_breakdown": {
            "category_base_weight": base_weight,
            "confidence_points": confidence_points,
            "consensus_points": consensus_points,
            "attack_probability": round(attack_prob, 6),
            "multiclass_confidence": round(float(multiclass_confidence), 6),
        },
        "recommended_action": RECOMMENDED_ACTIONS.get(
            threat_category,
            "Inspect flow telemetry, verify source/destination reputation, and apply containment rules if unauthorized.",
        ),
    }


def build_alert_for_event(event: DetectionEvent) -> SecurityAlert | None:
    """Create an unsaved SecurityAlert ORM object if the event exceeds alert thresholds."""
    assessment = compute_risk_assessment(
        binary_prediction=event.binary_prediction,
        binary_confidence=event.binary_confidence,
        multiclass_prediction=event.multiclass_prediction,
        multiclass_confidence=event.multiclass_confidence,
        probabilities=event.probabilities,
    )
    if assessment is None:
        return None

    return SecurityAlert(
        event_id=event.id,
        job_id=event.job_id,
        threat_category=assessment["threat_category"],
        severity=assessment["severity"],
        priority_rank=assessment["priority_rank"],
        risk_score=assessment["risk_score"],
        score_breakdown=assessment["score_breakdown"],
        recommended_action=assessment["recommended_action"],
        status="open",
    )