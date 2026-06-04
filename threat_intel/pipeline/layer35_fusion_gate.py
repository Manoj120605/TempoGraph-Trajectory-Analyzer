"""
Layer 3.5 - Fusion Gate
=======================
Merge host-level confidence from the graph and sequence detectors into
operationally useful alerts with severity and response guidance.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class UnifiedAlert:
    """Operational alert produced after detector fusion."""

    host_id: str
    combined_score: float
    sage_score: float
    lstm_score: float
    conflict_flag: bool
    timestamp: str
    source_domain: str = "lmd2023"
    anomaly_class: Optional[int] = None
    severity: str = "low"
    recommended_action: str = "monitor"
    review_reason: Optional[str] = None
    alert_id: str = field(default_factory=lambda: "")

    def __post_init__(self) -> None:
        if not self.alert_id:
            import uuid

            self.alert_id = str(uuid.uuid4())


class FusionGate:
    """Fuse GraphSAGE and LSTM outputs into a unified host alert stream."""

    def __init__(self, config: dict):
        fusion_cfg = config["fusion"]
        decision_cfg = config.get("decision", {})
        self.w_sage = float(fusion_cfg["weight_sage"])
        self.w_lstm = float(fusion_cfg["weight_lstm"])
        self.co_occ_threshold = float(fusion_cfg["co_occurrence_threshold"])
        self.co_occ_boost = float(fusion_cfg["co_occurrence_boost"])
        self.conflict_high = float(fusion_cfg["conflict_high_threshold"])
        self.conflict_low = float(fusion_cfg["conflict_low_threshold"])
        self.severity_critical = float(decision_cfg.get("severity_critical", 0.85))
        self.severity_high = float(decision_cfg.get("severity_high", 0.65))
        self.severity_medium = float(decision_cfg.get("severity_medium", 0.40))

    def fuse(
        self,
        sage_scores: Dict[str, float],
        lstm_scores: Dict[str, float],
        source_domain: str = "lmd2023",
        lstm_classes: Optional[Dict[str, int]] = None,
    ) -> List[UnifiedAlert]:
        all_hosts = set(sage_scores) | set(lstm_scores)
        now_ts = datetime.now(timezone.utc).isoformat()
        alerts: List[UnifiedAlert] = []

        for host_id in sorted(all_hosts):
            sage_score = float(sage_scores.get(host_id, 0.0))
            lstm_score = float(lstm_scores.get(host_id, 0.0))
            combined_score = self.w_sage * sage_score + self.w_lstm * lstm_score

            if sage_score > self.co_occ_threshold and lstm_score > self.co_occ_threshold:
                combined_score = min(1.0, combined_score * self.co_occ_boost)

            conflict = (
                (sage_score > self.conflict_high and lstm_score < self.conflict_low)
                or (lstm_score > self.conflict_high and sage_score < self.conflict_low)
            )
            anomaly_class = None if lstm_classes is None else lstm_classes.get(host_id)
            severity = self._severity_from_score(combined_score)
            review_reason = "detector_conflict" if conflict else None
            recommended_action = self._recommended_action(severity, anomaly_class, conflict)

            alerts.append(
                UnifiedAlert(
                    host_id=host_id,
                    combined_score=round(combined_score, 6),
                    sage_score=round(sage_score, 6),
                    lstm_score=round(lstm_score, 6),
                    conflict_flag=conflict,
                    timestamp=now_ts,
                    source_domain=source_domain,
                    anomaly_class=anomaly_class,
                    severity=severity,
                    recommended_action=recommended_action,
                    review_reason=review_reason,
                )
            )

        logger.info(
            "[FusionGate] Produced %d alerts (%d conflicts, %d critical/high).",
            len(alerts),
            sum(int(alert.conflict_flag) for alert in alerts),
            sum(int(alert.severity in {"critical", "high"}) for alert in alerts),
        )
        return alerts

    def filter_by_threshold(self, alerts: List[UnifiedAlert], threshold: float) -> List[UnifiedAlert]:
        return [alert for alert in alerts if alert.combined_score >= threshold]

    def _severity_from_score(self, score: float) -> str:
        if score >= self.severity_critical:
            return "critical"
        if score >= self.severity_high:
            return "high"
        if score >= self.severity_medium:
            return "medium"
        return "low"

    @staticmethod
    def _recommended_action(severity: str, anomaly_class: Optional[int], conflict: bool) -> str:
        if conflict:
            return "manual_review"
        if severity == "critical":
            return "quarantine_host"
        if severity == "high":
            return "isolate_and_collect_forensics"
        if anomaly_class == 1:
            return "rate_limit_and_trace_sources"
        if anomaly_class in {2, 3}:
            return "triage_endpoint_and_rotate_credentials"
        if severity == "medium":
            return "investigate_session_chain"
        return "monitor"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from threat_intel.runtime import DEFAULT_CONFIG_PATH, load_config

    cfg = load_config(DEFAULT_CONFIG_PATH)
    gate = FusionGate(cfg)
    alerts = gate.fuse(
        {"host_001": 0.85, "host_002": 0.2, "host_003": 0.75, "host_004": 0.1},
        {"host_001": 0.8, "host_002": 0.9, "host_003": 0.15, "host_005": 0.6},
        lstm_classes={"host_001": 1, "host_002": 1, "host_005": 3},
    )
    for alert in alerts:
        print(
            f"{alert.host_id}: score={alert.combined_score:.3f} severity={alert.severity} "
            f"action={alert.recommended_action} conflict={alert.conflict_flag}"
        )
    print("layer35_fusion_gate.py: OK")
