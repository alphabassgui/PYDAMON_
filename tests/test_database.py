"""Round-trip test for the non-blocking SQLite event log."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from pydamon.storage.database import EventDatabase
from pydamon.storage.evidence import EventRecord


def test_events_are_written_and_readable(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "events.db"  # parent dir is created lazily
    db = EventDatabase(str(db_path))
    db.start()
    db.log(EventRecord(ts=1.0, track_id=7, state="REVIEW", risk=40.0))
    db.log(
        EventRecord(
            ts=2.0,
            track_id=7,
            state="CHEATING_RISK",
            risk=80.0,
            clip_path="data/clips/track7_2000.mp4",
        )
    )
    db.close()  # flushes the writer thread

    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute(
            "SELECT ts, track_id, state, risk, clip_path FROM events ORDER BY ts"
        ).fetchall()
    finally:
        conn.close()

    assert rows == [
        (1.0, 7, "REVIEW", 40.0, None),
        (2.0, 7, "CHEATING_RISK", 80.0, "data/clips/track7_2000.mp4"),
    ]
