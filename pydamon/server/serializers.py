"""Pure JSON serializers for the operator-console WebSocket payload.

Kept free of FastAPI / cv2 / uvicorn imports so they are trivial to unit-test.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from pydamon.analytics.contracts import StudentRiskStatus
from pydamon.ui.hud_renderer import HudTelemetry


def telemetry_payload(tel: HudTelemetry) -> dict[str, Any]:
    """Serialize :class:`HudTelemetry` into the WS ``telemetry`` field."""
    return {
        "source": tel.source,
        "fps": round(float(tel.fps), 2),
        "tracked": int(tel.tracked_count),
        "normal": int(tel.normal_count),
        "review": int(tel.review_count),
        "cheating": int(tel.cheating_count),
    }


def status_payload(statuses: Iterable[StudentRiskStatus]) -> list[dict[str, Any]]:
    """Serialize per-track statuses, sorted by risk desc then track_id asc."""
    ordered = sorted(statuses, key=lambda s: (-float(s.risk), int(s.track_id)))
    return [
        {
            "track_id": int(s.track_id),
            "risk": round(float(s.risk), 2),
            "state": s.state,
            "reason": s.reason,
            "last_seen_t": round(float(s.last_seen_t), 3),
        }
        for s in ordered
    ]
