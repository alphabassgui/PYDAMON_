"""Tests for :mod:`pydamon.ingestion.stream_reader` — no cv2, no real I/O."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from pydamon.config_schema import AppConfig, IngestionCfg
from pydamon.ingestion.stream_reader import (
    LatestFrameBuffer,
    StreamReader,
    backoff_schedule,
    classify_source,
)

# ---------- fakes ----------


class StickyCapture:
    """Fake cv2-like capture. Yields scripted frames, then sticks on the last."""

    def __init__(self, frames: list[np.ndarray], *, opened: bool = True) -> None:
        self._frames = list(frames)
        self._last: np.ndarray | None = frames[-1] if frames else None
        self._opened = opened
        self._released = False

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self._opened or self._released:
            return False, None
        if self._frames:
            f = self._frames.pop(0)
            self._last = f
            return True, f
        if self._last is None:
            return False, None
        return True, self._last

    def isOpened(self) -> bool:
        return self._opened and not self._released

    def release(self) -> None:
        self._released = True


class SequentialCapture:
    """Fake capture that yields frames once, then (False, None)."""

    def __init__(self, frames: list[np.ndarray]) -> None:
        self._frames = list(frames)
        self._released = False

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._released or not self._frames:
            return False, None
        return True, self._frames.pop(0)

    def isOpened(self) -> bool:
        return not self._released

    def release(self) -> None:
        self._released = True


class DeadCapture:
    """A capture that reports not-opened and returns failures."""

    def read(self) -> tuple[bool, np.ndarray | None]:
        return False, None

    def isOpened(self) -> bool:
        return False

    def release(self) -> None:
        return None


# ---------- helpers ----------


def _fast_cfg(cfg: AppConfig) -> AppConfig:
    """Shrink ingestion timings so threaded tests complete sub-second."""
    fast = IngestionCfg(
        stale_timeout_s=0.05,
        reconnect_backoff_base_s=0.01,
        reconnect_backoff_max_s=0.05,
        reconnect_backoff_factor=2.0,
        capture_buffer_size=1,
    )
    return cfg.model_copy(update={"ingestion": fast})


# ---------- classify_source ----------


@pytest.mark.parametrize(
    "src,expected",
    [
        (0, "webcam"),
        (1, "webcam"),
        ("0", "webcam"),
        ("12", "webcam"),
        ("rtsp://cam.local/stream", "rtsp"),
        ("RTSP://cam.local/stream", "rtsp"),
        ("rtmp://x", "rtsp"),
        ("http://x", "rtsp"),
        ("HTTPS://x", "rtsp"),
        ("/tmp/video.mp4", "file"),
        ("relative/file.avi", "file"),
        ("C:\\videos\\clip.mp4", "file"),
    ],
)
def test_classify_source(src: int | str, expected: str) -> None:
    assert classify_source(src) == expected


# ---------- backoff_schedule ----------


def test_backoff_zero_returns_base() -> None:
    cfg = IngestionCfg(
        stale_timeout_s=1.0,
        reconnect_backoff_base_s=0.5,
        reconnect_backoff_max_s=10.0,
        reconnect_backoff_factor=2.0,
        capture_buffer_size=1,
    )
    assert backoff_schedule(0, cfg) == pytest.approx(0.5)


def test_backoff_grows_and_caps() -> None:
    cfg = IngestionCfg(
        stale_timeout_s=1.0,
        reconnect_backoff_base_s=0.5,
        reconnect_backoff_max_s=3.0,
        reconnect_backoff_factor=2.0,
        capture_buffer_size=1,
    )
    assert backoff_schedule(1, cfg) == pytest.approx(1.0)
    assert backoff_schedule(2, cfg) == pytest.approx(2.0)
    assert backoff_schedule(3, cfg) == pytest.approx(3.0)  # capped
    assert backoff_schedule(20, cfg) == pytest.approx(3.0)  # capped


def test_backoff_rejects_negative() -> None:
    cfg = IngestionCfg(
        stale_timeout_s=1.0,
        reconnect_backoff_base_s=0.5,
        reconnect_backoff_max_s=3.0,
        reconnect_backoff_factor=2.0,
        capture_buffer_size=1,
    )
    with pytest.raises(ValueError):
        backoff_schedule(-1, cfg)


# ---------- LatestFrameBuffer ----------


def test_buffer_empty_returns_none() -> None:
    buf = LatestFrameBuffer()
    assert buf.get() is None


def test_buffer_drops_oldest() -> None:
    buf = LatestFrameBuffer()
    a = np.full((2, 2), 1, dtype=np.uint8)
    b = np.full((2, 2), 2, dtype=np.uint8)
    buf.put(a, 1.0)
    buf.put(b, 2.0)
    got = buf.get()
    assert got is not None
    frame, ts = got
    assert ts == 2.0
    np.testing.assert_array_equal(frame, b)


def test_buffer_concurrent_access_does_not_corrupt() -> None:
    buf = LatestFrameBuffer()
    a = np.full((4, 4), 7, dtype=np.uint8)
    stop = threading.Event()

    def writer() -> None:
        i = 0
        while not stop.is_set():
            buf.put(a, float(i))
            i += 1

    def reader() -> None:
        while not stop.is_set():
            buf.get()

    threads = [threading.Thread(target=writer), threading.Thread(target=reader)]
    for t in threads:
        t.start()
    time.sleep(0.05)
    stop.set()
    for t in threads:
        t.join(timeout=1.0)
    final = buf.get()
    assert final is not None
    np.testing.assert_array_equal(final[0], a)


# ---------- StreamReader: live drops stale frames ----------


def _wait_for(predicate, timeout: float = 1.0, step: float = 0.01) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(step)
    return predicate()


def test_live_source_returns_freshest_frame(cfg: AppConfig) -> None:
    frame_a = np.full((2, 2), 1, dtype=np.uint8)
    frame_b = np.full((2, 2), 2, dtype=np.uint8)
    cap = StickyCapture([frame_a, frame_b])

    def factory(src: int | str) -> StickyCapture:
        return cap

    reader = StreamReader(0, _fast_cfg(cfg), capture_factory=factory)
    reader.start()
    try:
        assert _wait_for(lambda: reader.read() is not None)
        time.sleep(0.03)
        got = reader.read()
        assert got is not None
        frame, _ts = got
        np.testing.assert_array_equal(frame, frame_b)
    finally:
        reader.stop()


# ---------- StreamReader: file sequential ----------


def test_file_source_reads_sequentially_then_ends(cfg: AppConfig) -> None:
    frames = [np.full((2, 2), i, dtype=np.uint8) for i in range(1, 5)]
    cap = SequentialCapture(frames)

    def factory(src: int | str) -> SequentialCapture:
        return cap

    reader = StreamReader("clip.mp4", _fast_cfg(cfg), capture_factory=factory)
    reader.start()
    try:
        collected: list[np.ndarray] = []
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline and len(collected) < 4:
            got = reader.read()
            if got is not None:
                collected.append(got[0])
            elif reader.status == "ENDED":
                break
        assert len(collected) == 4
        for i, f in enumerate(collected, start=1):
            np.testing.assert_array_equal(f, np.full((2, 2), i, dtype=np.uint8))
        assert _wait_for(lambda: reader.status == "ENDED")
    finally:
        reader.stop()


# ---------- StreamReader: signal-lost → reconnect → live ----------


def test_signal_lost_then_reconnect(cfg: AppConfig) -> None:
    good_frame = np.full((2, 2), 9, dtype=np.uint8)
    state = {"recovered": False, "calls": 0}

    def factory(src: int | str):  # type: ignore[no-untyped-def]
        state["calls"] += 1
        if state["recovered"]:
            return StickyCapture([good_frame])
        return DeadCapture()

    reader = StreamReader(0, _fast_cfg(cfg), capture_factory=factory)
    reader.start()
    try:
        assert _wait_for(
            lambda: reader.status in ("SIGNAL_LOST", "RECONNECTING"), timeout=1.0
        )
        state["recovered"] = True
        assert _wait_for(lambda: reader.status == "LIVE", timeout=1.0)
        got = reader.read()
        assert got is not None
        np.testing.assert_array_equal(got[0], good_frame)
    finally:
        reader.stop()


# ---------- StreamReader: stop() joins thread ----------


def test_stop_joins_thread(cfg: AppConfig) -> None:
    cap = StickyCapture([np.zeros((2, 2), dtype=np.uint8)])
    reader = StreamReader(0, _fast_cfg(cfg), capture_factory=lambda _s: cap)
    reader.start()
    thread = reader._thread
    assert thread is not None
    reader.stop()
    assert not thread.is_alive()
