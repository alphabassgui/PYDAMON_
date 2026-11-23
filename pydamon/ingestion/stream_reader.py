"""Threaded frame ingestion from RTSP, webcam, or video-file sources.

Live sources (RTSP, webcam) push into a drop-oldest single-slot buffer so the
consumer always gets the freshest frame (FR-03). File sources push into a
tiny bounded queue so every frame is seen in order, keeping calibration
deterministic. On stale/failed reads for live sources, the reader thread
transparently re-opens the capture with exponential backoff (FR-02) —
without crashing the process and without touching any external state.
"""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable
from typing import Literal, Protocol

import numpy as np

from pydamon.config_schema import AppConfig, IngestionCfg

SourceKind = Literal["rtsp", "webcam", "file"]
Status = Literal["LIVE", "SIGNAL_LOST", "RECONNECTING", "ENDED"]

_LIVE_KINDS: frozenset[SourceKind] = frozenset(("rtsp", "webcam"))
_URL_PREFIXES: tuple[str, ...] = ("rtsp://", "rtmp://", "http://", "https://")
_FILE_QUEUE_MAXSIZE = 1
_THREAD_JOIN_TIMEOUT_S = 2.0
_READ_POLL_TIMEOUT_S = 0.1


class CaptureLike(Protocol):
    """Subset of ``cv2.VideoCapture`` the reader actually uses."""

    def read(self) -> tuple[bool, np.ndarray | None]: ...
    def isOpened(self) -> bool: ...
    def release(self) -> None: ...


def classify_source(source: int | str) -> SourceKind:
    """Classify a capture source as ``rtsp``, ``webcam``, or ``file``.

    Rules: ``int`` or all-digit string → webcam; strings starting with
    ``rtsp://``/``rtmp://``/``http://``/``https://`` (case-insensitive) →
    rtsp; anything else is treated as a file path.
    """
    if isinstance(source, int):
        return "webcam"
    s = source.strip()
    lower = s.lower()
    if lower.startswith(_URL_PREFIXES):
        return "rtsp"
    if s.isdigit():
        return "webcam"
    return "file"


def backoff_schedule(attempt: int, cfg: IngestionCfg) -> float:
    """Exponential backoff for reconnect attempts, capped at ``max``.

    ``attempt == 0`` returns ``base``; each subsequent attempt multiplies by
    ``factor``, clamped to ``reconnect_backoff_max_s``. Pure.
    """
    if attempt < 0:
        raise ValueError(f"attempt must be >= 0, got {attempt}")
    delay = cfg.reconnect_backoff_base_s * (cfg.reconnect_backoff_factor**attempt)
    return min(delay, cfg.reconnect_backoff_max_s)


class LatestFrameBuffer:
    """Thread-safe single-slot frame buffer with drop-oldest semantics."""

    __slots__ = ("_lock", "_frame", "_ts")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._ts: float | None = None

    def put(self, frame: np.ndarray, ts: float) -> None:
        """Overwrite any unread frame with ``frame``."""
        with self._lock:
            self._frame = frame
            self._ts = ts

    def get(self) -> tuple[np.ndarray, float] | None:
        """Return the latest ``(frame, ts)`` or ``None`` if nothing was ever put."""
        with self._lock:
            if self._frame is None or self._ts is None:
                return None
            return self._frame, self._ts


def _default_capture_factory(source: int | str, buffer_size: int = 1) -> CaptureLike:
    import cv2  # lazy so tests never import cv2

    cap = cv2.VideoCapture(source)
    # Keep the internal buffer tiny so network (RTSP/MJPEG) streams stay live
    # instead of accumulating latency when inference is slower than the feed.
    # Some backends ignore this; it is a hint, never required.
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, int(buffer_size))
    except Exception:
        pass
    return cap


class StreamReader:
    """Dedicated reader thread for a single capture source.

    Live sources (rtsp/webcam) use a drop-oldest :class:`LatestFrameBuffer`;
    file sources use a tiny bounded queue so every frame is delivered in
    order. Reconnect is automatic for live sources and never crashes the
    process; it only re-opens the capture — no external state is touched.
    """

    def __init__(
        self,
        source: int | str,
        cfg: AppConfig,
        *,
        capture_factory: Callable[[int | str], CaptureLike] | None = None,
    ) -> None:
        self._source = source
        self._cfg = cfg
        self._ing = cfg.ingestion
        self._factory: Callable[[int | str], CaptureLike]
        if capture_factory is not None:
            self._factory = capture_factory
        else:
            buffer_size = cfg.ingestion.capture_buffer_size

            def _factory(src: int | str) -> CaptureLike:
                return _default_capture_factory(src, buffer_size)

            self._factory = _factory
        self._kind: SourceKind = classify_source(source)

        self._buffer = LatestFrameBuffer()
        self._file_queue: queue.Queue[tuple[np.ndarray, float]] = queue.Queue(
            maxsize=_FILE_QUEUE_MAXSIZE
        )
        self._status: Status = "SIGNAL_LOST"
        self._status_lock = threading.Lock()
        self._last_frame_ts: float | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._cap: CaptureLike | None = None

    @property
    def status(self) -> Status:
        with self._status_lock:
            return self._status

    @property
    def kind(self) -> SourceKind:
        return self._kind

    def _set_status(self, s: Status) -> None:
        with self._status_lock:
            self._status = s

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("StreamReader already started")
        try:
            self._cap = self._factory(self._source)
        except Exception:
            self._cap = None
        if self._cap is not None and self._cap.isOpened():
            self._set_status("LIVE")
        else:
            self._set_status("SIGNAL_LOST")
        self._thread = threading.Thread(target=self._run, daemon=True, name="StreamReader")
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=_THREAD_JOIN_TIMEOUT_S)
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

    def read(self) -> tuple[np.ndarray, float] | None:
        """Return the next frame for the consumer.

        Live kinds: returns the freshest buffered ``(frame, ts)`` or ``None``.
        File kinds: pops the next frame in order, or ``None`` after ``ENDED``.
        """
        if self._kind in _LIVE_KINDS:
            return self._buffer.get()
        try:
            return self._file_queue.get(timeout=_READ_POLL_TIMEOUT_S)
        except queue.Empty:
            if self.status == "ENDED":
                return None
            return None

    def _run(self) -> None:
        if self._kind in _LIVE_KINDS:
            self._run_live()
        else:
            self._run_file()

    def _run_live(self) -> None:
        while not self._stop_event.is_set():
            cap = self._cap
            if cap is None or not cap.isOpened():
                self._reconnect()
                continue
            try:
                ok, frame = cap.read()
            except Exception:
                ok, frame = False, None
            now = time.monotonic()
            if ok and frame is not None:
                self._buffer.put(frame, now)
                self._last_frame_ts = now
                self._set_status("LIVE")
                continue
            last = self._last_frame_ts
            if last is None or (now - last) > self._ing.stale_timeout_s:
                self._set_status("SIGNAL_LOST")
                self._reconnect()

    def _run_file(self) -> None:
        cap = self._cap
        if cap is None or not cap.isOpened():
            self._set_status("ENDED")
            return
        while not self._stop_event.is_set():
            try:
                ok, frame = cap.read()
            except Exception:
                ok, frame = False, None
            if not ok or frame is None:
                self._set_status("ENDED")
                return
            now = time.monotonic()
            while not self._stop_event.is_set():
                try:
                    self._file_queue.put((frame, now), timeout=_READ_POLL_TIMEOUT_S)
                    break
                except queue.Full:
                    continue

    def _reconnect(self) -> None:
        self._set_status("RECONNECTING")
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        attempt = 0
        while not self._stop_event.is_set():
            delay = backoff_schedule(attempt, self._ing)
            if self._stop_event.wait(timeout=delay):
                return
            try:
                new_cap = self._factory(self._source)
            except Exception:
                new_cap = None
            if new_cap is not None and new_cap.isOpened():
                self._cap = new_cap
                self._last_frame_ts = time.monotonic()
                self._set_status("LIVE")
                return
            if new_cap is not None:
                try:
                    new_cap.release()
                except Exception:
                    pass
            attempt += 1
