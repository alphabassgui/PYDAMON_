"""FastAPI live operator console.

The server is invoked by :mod:`pydamon.main` only when ``--web`` is passed.
It runs in a daemon thread next to the pipeline loop and reads from a shared
:class:`pydamon.server.state.OperatorState` using drop-oldest semantics so
that the pipeline tick never blocks on network IO (Invariant #5).
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import (
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    StreamingResponse,
)
from pydantic import BaseModel, Field

from pydamon.analytics.temporal import RiskEngine
from pydamon.config_schema import ServerCfg
from pydamon.runtime import calibration_snippet_yaml
from pydamon.server.serializers import status_payload, telemetry_payload
from pydamon.server.state import OperatorState

_MJPEG_BOUNDARY = "pydamonframe"
_PLACEHOLDER_SHAPE = (8, 8, 3)
_WEB_INDEX = Path(__file__).resolve().parents[2] / "web" / "index.html"


class CalibrationPayload(BaseModel):
    """Body for ``POST /calibration``.

    All fields are optional; omitted ones leave the engine unchanged.
    ``tau_presence`` is accepted as an alias for ``tau_prox`` so clients that
    use the design-spec wording keep working.
    """

    alpha_gain: float | None = Field(default=None, gt=0.0)
    beta_decay: float | None = Field(default=None, gt=0.0)
    tau_prox: float | None = Field(default=None, gt=0.0)
    tau_presence: float | None = Field(default=None, gt=0.0)


def _encode_jpeg(frame: np.ndarray, quality: int) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("cv2.imencode failed")
    return bytes(buf.tobytes())


def _placeholder_jpeg(quality: int) -> bytes:
    canvas = np.zeros(_PLACEHOLDER_SHAPE, dtype=np.uint8)
    return _encode_jpeg(canvas, quality)


def _read_index_html() -> str:
    if not _WEB_INDEX.exists():
        return (
            "<!doctype html><title>PYDAMON_</title>"
            "<h1>PYDAMON_ console</h1>"
            "<p>web/index.html is missing from the repo.</p>"
        )
    return _WEB_INDEX.read_text(encoding="utf-8")


def create_app(state: OperatorState, engine: RiskEngine, cfg: ServerCfg) -> FastAPI:
    """Build the FastAPI app wired to ``state`` and ``engine``."""
    app = FastAPI(title="PYDAMON_ live console", docs_url=None, redoc_url=None)

    stream_period = 1.0 / float(cfg.stream_fps)
    ws_period = float(cfg.ws_interval_s)
    jpeg_quality = int(cfg.jpeg_quality)

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        return HTMLResponse(_read_index_html())

    @app.get("/stream.mjpg")
    async def stream_mjpg() -> StreamingResponse:
        async def gen() -> AsyncIterator[bytes]:
            while True:
                snap = state.frame.get()
                if snap is None:
                    payload = _placeholder_jpeg(jpeg_quality)
                else:
                    frame, _ts = snap
                    payload = _encode_jpeg(frame, jpeg_quality)
                yield (
                    f"--{_MJPEG_BOUNDARY}\r\n"
                    f"Content-Type: image/jpeg\r\n"
                    f"Content-Length: {len(payload)}\r\n\r\n"
                ).encode("ascii") + payload + b"\r\n"
                await asyncio.sleep(stream_period)

        media = f"multipart/x-mixed-replace; boundary={_MJPEG_BOUNDARY}"
        return StreamingResponse(gen(), media_type=media)

    @app.websocket("/ws")
    async def ws_status(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            while True:
                snap = state.status.get()
                if snap is not None:
                    payload: dict[str, Any] = {
                        "t": round(float(snap.t), 3),
                        "telemetry": telemetry_payload(snap.telemetry),
                        "students": status_payload(snap.statuses),
                    }
                else:
                    payload = {"t": 0.0, "telemetry": None, "students": []}
                await websocket.send_json(payload)
                await asyncio.sleep(ws_period)
        except WebSocketDisconnect:
            return

    @app.get("/calibration")
    async def get_calibration() -> JSONResponse:
        return JSONResponse(
            {
                "alpha_gain": round(engine.alpha_gain, 4),
                "beta_decay": round(engine.beta_decay, 4),
                "tau_prox": round(engine.tau_prox, 4),
            }
        )

    @app.get("/calibration/export", response_class=PlainTextResponse)
    async def export_calibration() -> PlainTextResponse:
        """Paste-ready YAML of the current live calibration scalars.

        Live slider changes are not persisted to disk by design; this lets an
        operator copy a tuned setting straight into ``config/default.yaml``.
        """
        return PlainTextResponse(
            calibration_snippet_yaml(
                alpha_gain=engine.alpha_gain,
                beta_decay=engine.beta_decay,
                tau_presence=engine.tau_prox,
            )
        )

    @app.post("/calibration")
    async def post_calibration(body: CalibrationPayload) -> JSONResponse:
        tau = body.tau_prox if body.tau_prox is not None else body.tau_presence
        try:
            engine.set_calibration(
                alpha_gain=body.alpha_gain,
                beta_decay=body.beta_decay,
                tau_prox=tau,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse(
            {
                "alpha_gain": round(engine.alpha_gain, 4),
                "beta_decay": round(engine.beta_decay, 4),
                "tau_prox": round(engine.tau_prox, 4),
            }
        )

    return app


_WEB_SETTLE_DELAY_S = 0.05
_WEB_SHUTDOWN_JOIN_S = 2.0


@dataclass(slots=True)
class WebServer:
    """Handle for the uvicorn console thread, with a graceful ``stop``.

    ``serve`` returns one of these so the CLI can shut the web console down
    cleanly on exit instead of relying solely on daemon-thread teardown.
    """

    thread: threading.Thread
    _server: Any

    def stop(self, timeout: float = _WEB_SHUTDOWN_JOIN_S) -> None:
        """Ask uvicorn to exit its loop and join the thread (best-effort)."""
        self._server.should_exit = True
        self.thread.join(timeout=timeout)


def serve(
    state: OperatorState,
    engine: RiskEngine,
    cfg: ServerCfg,
    *,
    log_level: str = "warning",
) -> WebServer:
    """Run uvicorn in a daemon thread and return a :class:`WebServer` handle.

    The thread starts immediately; the caller does not need to ``join`` it
    (process exit tears the daemon down), but may call ``handle.stop()`` for
    a clean shutdown.
    """
    app = create_app(state, engine, cfg)
    config = uvicorn.Config(
        app,
        host=cfg.host,
        port=cfg.port,
        log_level=log_level,
        access_log=False,
        lifespan="off",
    )
    server = uvicorn.Server(config)

    def _run() -> None:
        try:
            server.run()
        except Exception as exc:  # pragma: no cover - startup failures surface here
            print(f"[pydamon] web server stopped: {exc}")

    thread = threading.Thread(target=_run, name="pydamon-web", daemon=True)
    thread.start()
    # Small settle delay so uvicorn's startup prints land before the HUD banner.
    time.sleep(_WEB_SETTLE_DELAY_S)
    return WebServer(thread=thread, _server=server)
