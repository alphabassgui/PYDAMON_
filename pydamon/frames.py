"""Pure helpers for extracting still frames from video for labelling.

Headless and OpenCV-free at import time so they can be unit-tested without a
video or a display. The actual frame I/O lives in ``scripts/extract_frames.py``.
"""

from __future__ import annotations


def should_extract(frame_index: int, every: int) -> bool:
    """True when ``frame_index`` (0-based) is one to keep, every ``every`` frames.

    ``every`` is the stride: ``every=30`` keeps frames 0, 30, 60, ... Raises if
    ``every`` is not a positive integer.
    """
    if every < 1:
        raise ValueError(f"every must be >= 1, got {every}")
    return frame_index % every == 0


def frame_filename(prefix: str, saved_index: int, pad: int = 5, ext: str = "jpg") -> str:
    """Zero-padded output name for a kept frame, e.g. ``frame_00000.jpg``.

    ``saved_index`` counts only the frames actually kept (not the source frame
    number), so filenames are contiguous.
    """
    if pad < 1:
        raise ValueError(f"pad must be >= 1, got {pad}")
    return f"{prefix}_{saved_index:0{pad}d}.{ext}"


def expected_saved_count(total_frames: int, every: int, max_frames: int | None) -> int:
    """How many frames an extraction will keep — for reporting/pre-flight.

    Counts indices ``0, every, 2*every, ...`` below ``total_frames``, capped at
    ``max_frames`` when given.
    """
    if every < 1:
        raise ValueError(f"every must be >= 1, got {every}")
    if total_frames <= 0:
        return 0
    kept = (total_frames + every - 1) // every
    if max_frames is not None:
        kept = min(kept, max_frames)
    return kept
