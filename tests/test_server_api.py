"""Integration tests for the FastAPI live operator console.

Uses ``fastapi.testclient.TestClient`` only — no camera, no model weights,
no live uvicorn process.
"""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from pydamon.analytics.contracts import StudentRiskStatus
from pydamon.analytics.temporal import RiskEngine
from pydamon.config_schema import AppConfig
from pydamon.server.api import create_app
from pydamon.server.state import OperatorState
from pydamon.ui.hud_renderer import HudTelemetry


@pytest.fixture
def engine(cfg: AppConfig) -> RiskEngine:
    return RiskEngine(cfg.temporal, cfg.eviction, tau_prox=cfg.spatial.tau_presence)


@pytest.fixture
def state() -> OperatorState:
    s = OperatorState()
    s.publish(
        frame=np.zeros((4, 4, 3), dtype=np.uint8),
        telemetry=HudTelemetry(
            source="test",
            fps=15.0,
            tracked_count=2,
            normal_count=1,
            review_count=1,
            cheating_count=0,
        ),
        statuses=(
            StudentRiskStatus(track_id=1, risk=12.0, state="NORMAL", last_seen_t=0.1),
            StudentRiskStatus(track_id=2, risk=42.0, state="REVIEW", last_seen_t=0.1),
        ),
        t=0.1,
    )
    return s


@pytest.fixture
def client(cfg: AppConfig, state: OperatorState, engine: RiskEngine) -> TestClient:
    app = create_app(state, engine, cfg.server)
    return TestClient(app)


def test_index_serves_html(client: TestClient) -> None:
    r = client.get("/")
    assert r.status_code == 200
    body = r.text.lower()
    assert "<html" in body
    assert "pydamon" in body


def test_get_calibration_returns_current_values(
    client: TestClient, cfg: AppConfig
) -> None:
    r = client.get("/calibration")
    assert r.status_code == 200
    data = r.json()
    assert data["alpha_gain"] == pytest.approx(cfg.temporal.alpha_gain, abs=1e-3)
    assert data["beta_decay"] == pytest.approx(cfg.temporal.beta_decay, abs=1e-3)
    assert data["tau_prox"] == pytest.approx(cfg.spatial.tau_presence, abs=1e-3)


def test_post_calibration_updates_engine(client: TestClient, engine: RiskEngine) -> None:
    r = client.post(
        "/calibration",
        json={"alpha_gain": 42.5, "beta_decay": 9.0, "tau_prox": 2.0},
    )
    assert r.status_code == 200
    assert engine.alpha_gain == pytest.approx(42.5)
    assert engine.beta_decay == pytest.approx(9.0)
    assert engine.tau_prox == pytest.approx(2.0)

    r2 = client.get("/calibration")
    assert r2.json()["alpha_gain"] == pytest.approx(42.5)


def test_post_calibration_tau_presence_alias(
    client: TestClient, engine: RiskEngine
) -> None:
    r = client.post("/calibration", json={"tau_presence": 1.75})
    assert r.status_code == 200
    assert engine.tau_prox == pytest.approx(1.75)


def test_post_calibration_rejects_invalid(client: TestClient) -> None:
    r = client.post("/calibration", json={"alpha_gain": -1.0})
    assert r.status_code == 422  # pydantic gt=0.0 rejects


def test_export_calibration_returns_pasteable_yaml(
    client: TestClient, engine: RiskEngine
) -> None:
    import yaml

    engine.set_calibration(alpha_gain=31.0, beta_decay=7.0, tau_prox=1.5)
    r = client.get("/calibration/export")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/plain")
    parsed = yaml.safe_load(r.text)
    assert parsed["temporal"]["alpha_gain"] == pytest.approx(31.0)
    assert parsed["temporal"]["beta_decay"] == pytest.approx(7.0)
    assert parsed["spatial"]["tau_presence"] == pytest.approx(1.5)


def test_ws_pushes_status_payload(client: TestClient) -> None:
    with client.websocket_connect("/ws") as ws:
        payload = ws.receive_json()
    assert "telemetry" in payload
    assert "students" in payload
    assert payload["telemetry"]["tracked"] == 2
    # Highest-risk track first.
    assert payload["students"][0]["track_id"] == 2


def test_stream_endpoint_returns_mjpeg(client: TestClient) -> None:
    with client.stream("GET", "/stream.mjpg") as r:
        assert r.status_code == 200
        assert "multipart/x-mixed-replace" in r.headers["content-type"]
        # Pull a single chunk to confirm the generator produces data.
        first = next(r.iter_bytes(chunk_size=256))
        assert b"Content-Type: image/jpeg" in first
