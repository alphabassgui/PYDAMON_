"""Thread-safe shared store between the pipeline loop and the web server.

The pipeline publishes the latest annotated frame and status snapshot each
tick; the server reads them from another thread. The store uses single-slot
drop-oldest semantics (same shape as
:class:`pydamon.ingestion.stream_reader.LatestFrameBuffer`) so the server
always sees the freshest tick and the pipeline never blocks on a socket.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

import numpy as np

from pydamon.analytics.contracts import StudentRiskStatus
from pydamon.ui.hud_renderer import HudTelemetry


@dataclass(frozen=True, slots=True)
class StatusSnapshot:
    """One pipeline tick's worth of operator-facing state."""

    telemetry: HudTelemetry
    statuses: tuple[StudentRiskStatus, ...] = field(default_factory=tuple)
    t: float = 0.0


class _LatestFrame:
    """Single-slot drop-oldest frame slot, shared across threads."""

    __slots__ = ("_lock", "_frame", "_ts")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._ts: float | None = None

    def put(self, frame: np.ndarray, ts: float) -> None:
        with self._lock:
            self._frame = frame
            self._ts = ts

    def get(self) -> tuple[np.ndarray, float] | None:
        with self._lock:
            if self._frame is None or self._ts is None:
                return None
            return self._frame, self._ts


class _LatestStatus:
    """Single-slot drop-oldest status snapshot."""

    __slots__ = ("_lock", "_snap")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._snap: StatusSnapshot | None = None

    def put(self, snap: StatusSnapshot) -> None:
        with self._lock:
            self._snap = snap

    def get(self) -> StatusSnapshot | None:
        with self._lock:
            return self._snap


class OperatorState:
    """Bundle of the two drop-oldest stores the server reads from."""

    __slots__ = ("frame", "status")

    def __init__(self) -> None:
        self.frame = _LatestFrame()
        self.status = _LatestStatus()

    def publish(
        self,
        *,
        frame: np.ndarray,
        telemetry: HudTelemetry,
        statuses: tuple[StudentRiskStatus, ...],
        t: float,
    ) -> None:
        """Atomically publish a new frame + status snapshot."""
        self.frame.put(frame, t)
        self.status.put(StatusSnapshot(telemetry=telemetry, statuses=statuses, t=t))
