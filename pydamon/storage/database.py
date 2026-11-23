"""Non-blocking SQLite event log (architectural invariant #5).

A dedicated writer thread owns the sqlite connection; callers enqueue
:class:`~pydamon.storage.evidence.EventRecord` rows from the frame loop via
:meth:`EventDatabase.log`, which uses ``put_nowait`` and drops rather than
blocks when the queue is full. Nothing touches the DB on the hot path.
"""

from __future__ import annotations

import queue
import sqlite3
import threading
import time
from pathlib import Path

from pydamon.storage.evidence import EventRecord

_SENTINEL = object()

_CREATE = (
    "CREATE TABLE IF NOT EXISTS events ("
    "id INTEGER PRIMARY KEY AUTOINCREMENT, "
    "ts REAL NOT NULL, "
    "track_id INTEGER NOT NULL, "
    "state TEXT NOT NULL, "
    "risk REAL NOT NULL, "
    "clip_path TEXT, "
    "created_at REAL NOT NULL)"
)
_INSERT = (
    "INSERT INTO events (ts, track_id, state, risk, clip_path, created_at) "
    "VALUES (?, ?, ?, ?, ?, ?)"
)


class EventDatabase:
    """Append-only event sink backed by a background sqlite writer thread."""

    def __init__(self, db_path: str, *, queue_max: int = 256) -> None:
        self._path = db_path
        self._q: queue.Queue[object] = queue.Queue(maxsize=queue_max)
        self._thread = threading.Thread(
            target=self._run, name="pydamon-db", daemon=True
        )
        self._started = False
        self.dropped = 0

    def start(self) -> None:
        if not self._started:
            self._started = True
            self._thread.start()

    def log(self, record: EventRecord) -> None:
        """Enqueue a row for the writer thread (never blocks the frame loop)."""
        try:
            self._q.put_nowait(record)
        except queue.Full:
            self.dropped += 1

    def _run(self) -> None:
        Path(self._path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self._path)
        try:
            conn.execute(_CREATE)
            conn.commit()
            while True:
                item = self._q.get()
                if not isinstance(item, EventRecord):  # sentinel
                    break
                conn.execute(
                    _INSERT,
                    (
                        item.ts,
                        item.track_id,
                        item.state,
                        item.risk,
                        item.clip_path,
                        time.time(),
                    ),
                )
                conn.commit()
        finally:
            conn.close()

    def close(self) -> None:
        """Flush queued rows and stop the writer thread."""
        if self._started:
            self._q.put(_SENTINEL)
            self._thread.join(timeout=5.0)
            self._started = False
