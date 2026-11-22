"""Threaded frame ingestion for PYDAMON_ (Slice 3)."""

from __future__ import annotations

from pydamon.ingestion.stream_reader import (
    CaptureLike,
    LatestFrameBuffer,
    StreamReader,
    backoff_schedule,
    classify_source,
)

__all__ = [
    "CaptureLike",
    "LatestFrameBuffer",
    "StreamReader",
    "backoff_schedule",
    "classify_source",
]
