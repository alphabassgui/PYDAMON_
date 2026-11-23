"""Tests for the thread-safe shared store used by the live operator console."""

from __future__ import annotations

import threading

import numpy as np

from pydamon.analytics.contracts import StudentRiskStatus
from pydamon.server.state import OperatorState
from pydamon.ui.hud_renderer import HudTelemetry


def _tel(fps: float = 30.0) -> HudTelemetry:
    return HudTelemetry(
        source="0",
        fps=fps,
        tracked_count=0,
        normal_count=0,
        review_count=0,
        cheating_count=0,
    )


def test_empty_store_returns_none() -> None:
    state = OperatorState()
    assert state.frame.get() is None
    assert state.status.get() is None


def test_publish_sets_latest_only() -> None:
    state = OperatorState()
    f1 = np.zeros((2, 2, 3), dtype=np.uint8)
    f2 = np.ones((2, 2, 3), dtype=np.uint8)
    state.publish(frame=f1, telemetry=_tel(10.0), statuses=(), t=1.0)
    state.publish(frame=f2, telemetry=_tel(20.0), statuses=(), t=2.0)

    snap = state.frame.get()
    assert snap is not None
    got, ts = snap
    assert ts == 2.0
    assert np.array_equal(got, f2)

    s2 = state.status.get()
    assert s2 is not None and s2.telemetry.fps == 20.0 and s2.t == 2.0


def test_concurrent_writers_do_not_corrupt_state() -> None:
    state = OperatorState()
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    errors: list[BaseException] = []
    stop = threading.Event()

    def writer(val: float) -> None:
        try:
            for _ in range(500):
                state.publish(
                    frame=frame,
                    telemetry=_tel(val),
                    statuses=(
                        StudentRiskStatus(
                            track_id=int(val), risk=val, state="NORMAL", last_seen_t=val
                        ),
                    ),
                    t=val,
                )
        except BaseException as exc:  # pragma: no cover - would surface as failure
            errors.append(exc)
        finally:
            stop.set()

    threads = [threading.Thread(target=writer, args=(v,)) for v in (1.0, 2.0, 3.0)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)

    assert not errors
    snap = state.status.get()
    assert snap is not None
    assert snap.telemetry.fps in {1.0, 2.0, 3.0}
    assert len(snap.statuses) == 1
