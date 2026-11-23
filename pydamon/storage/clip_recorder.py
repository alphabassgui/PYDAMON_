"""Non-blocking MP4 ring-buffer clip recorder (architectural invariant #5).

Keeps the last ``pre_seconds`` of frames in memory. :meth:`ClipRecorder.trigger`
snapshots that pre-roll and keeps collecting ``post_seconds`` more, then hands
the frames to a background encoder thread. ``add_frame`` and ``trigger`` never
block on disk; only the worker thread touches the filesystem / OpenCV writer.
The encoder is injectable so the ring/queue logic can be tested without a codec.
"""

from __future__ import annotations

import queue
import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# (frames, output_path, fps) -> None
Encoder = Callable[[list[np.ndarray], str, float], None]

_SENTINEL = object()


def _cv2_encode(frames: list[np.ndarray], path: str, fps: float) -> None:
    """Default encoder: write frames to an MP4 via OpenCV's VideoWriter."""
    import cv2

    if not frames:
        return
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter.fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, fps, (w, h))
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()


@dataclass
class _Pending:
    path: str
    deadline: float  # stop collecting once a frame's ts reaches this
    frames: list[np.ndarray] = field(default_factory=list)


class ClipRecorder:
    """Pre/post-roll evidence clipper with a background encoder thread."""

    def __init__(
        self,
        *,
        clips_dir: str,
        fps: int,
        pre_seconds: float,
        post_seconds: float,
        encoder: Encoder | None = None,
        queue_max: int = 8,
    ) -> None:
        self._dir = Path(clips_dir)
        self._fps = float(fps)
        self._post = float(post_seconds)
        self._ring: deque[np.ndarray] = deque(maxlen=max(1, int(fps * pre_seconds)))
        self._pending: list[_Pending] = []
        self._encoder: Encoder = encoder or _cv2_encode
        self._q: queue.Queue[object] = queue.Queue(maxsize=queue_max)
        self._thread = threading.Thread(
            target=self._run, name="pydamon-clip", daemon=True
        )
        self._started = False

    def start(self) -> None:
        if not self._started:
            self._started = True
            self._thread.start()

    def add_frame(self, frame: np.ndarray, ts: float) -> None:
        """Buffer one frame (copied) into the pre-roll and any open captures."""
        fr = frame.copy()  # own the pixels: the caller mutates frames in place
        self._ring.append(fr)
        if not self._pending:
            return
        still_open: list[_Pending] = []
        for p in self._pending:
            p.frames.append(fr)
            if ts >= p.deadline:
                self._enqueue(p)
            else:
                still_open.append(p)
        self._pending = still_open

    def trigger(self, track_id: int, ts: float) -> str:
        """Start a clip from the current pre-roll; return its intended path."""
        self._dir.mkdir(parents=True, exist_ok=True)
        path = str(self._dir / f"track{track_id}_{int(ts * 1000)}.mp4")
        pending = _Pending(path=path, deadline=ts + self._post, frames=list(self._ring))
        if self._post <= 0.0:
            self._enqueue(pending)
        else:
            self._pending.append(pending)
        return path

    def _enqueue(self, pending: _Pending) -> None:
        try:
            self._q.put_nowait((pending.frames, pending.path))
        except queue.Full:
            pass  # drop the clip rather than stall the loop

    def _run(self) -> None:
        while True:
            item = self._q.get()
            if not isinstance(item, tuple):  # sentinel
                break
            frames, path = item
            try:
                self._encoder(frames, path, self._fps)
            except Exception:  # noqa: BLE001 — a bad encode must not kill the thread
                pass

    def close(self) -> None:
        """Finalize any open captures, flush the queue, stop the thread."""
        for p in self._pending:
            self._enqueue(p)
        self._pending.clear()
        if self._started:
            self._q.put(_SENTINEL)
            self._thread.join(timeout=10.0)
            self._started = False
