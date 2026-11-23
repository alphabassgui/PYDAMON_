"""Pure-unit tests for the WebSocket payload serializers."""

from __future__ import annotations

from pydamon.analytics.contracts import StudentRiskStatus
from pydamon.server.serializers import status_payload, telemetry_payload
from pydamon.ui.hud_renderer import HudTelemetry


def test_telemetry_payload_shape() -> None:
    tel = HudTelemetry(
        source="rtsp://cam",
        fps=29.35,
        tracked_count=4,
        normal_count=2,
        review_count=1,
        cheating_count=1,
    )
    out = telemetry_payload(tel)
    assert out == {
        "source": "rtsp://cam",
        "fps": 29.35,
        "tracked": 4,
        "normal": 2,
        "review": 1,
        "cheating": 1,
    }


def test_status_payload_sorted_by_risk_desc_then_track_id_asc() -> None:
    statuses = [
        StudentRiskStatus(track_id=3, risk=40.0, state="REVIEW", last_seen_t=1.0),
        StudentRiskStatus(track_id=1, risk=90.0, state="CHEATING_RISK", last_seen_t=1.0),
        StudentRiskStatus(track_id=5, risk=40.0, state="REVIEW", last_seen_t=1.0),
        StudentRiskStatus(track_id=2, risk=10.0, state="NORMAL", last_seen_t=1.0),
    ]
    rows = status_payload(statuses)
    assert [r["track_id"] for r in rows] == [1, 3, 5, 2]
    assert rows[0]["state"] == "CHEATING_RISK"
    assert rows[0]["risk"] == 90.0


def test_status_payload_empty() -> None:
    assert status_payload([]) == []
