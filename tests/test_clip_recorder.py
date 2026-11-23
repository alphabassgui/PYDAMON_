"""Tests for the ring-buffer clip recorder (injected encoder, no real codec)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from pydamon.storage.clip_recorder import ClipRecorder


class _FakeEncoder:
    def __init__(self) -> None:
        self.calls: list[tuple[int, str, float]] = []

    def __call__(self, frames: list[np.ndarray], path: str, fps: float) -> None:
        self.calls.append((len(frames), path, fps))


def _frame() -> np.ndarray:
    return np.zeros((4, 4, 3), dtype=np.uint8)


def _recorder(enc: _FakeEncoder, *, pre: float, post: float, tmp: Path) -> ClipRecorder:
    rec = ClipRecorder(
        clips_dir=str(tmp / "clips"),
        fps=10,
        pre_seconds=pre,
        post_seconds=post,
        encoder=enc,
    )
    rec.start()
    return rec


def test_preroll_only_encodes_ring_on_trigger(tmp_path: Path) -> None:
    enc = _FakeEncoder()
    rec = _recorder(enc, pre=1.0, post=0.0, tmp=tmp_path)  # ring maxlen = 10
    for i in range(15):  # only the last 10 survive in the ring
        rec.add_frame(_frame(), ts=i * 0.1)
    path = rec.trigger(track_id=3, ts=1.5)
    rec.close()

    assert len(enc.calls) == 1
    n_frames, enc_path, fps = enc.calls[0]
    assert n_frames == 10  # ring capacity
    assert enc_path == path
    assert fps == 10.0
    assert "track3_1500.mp4" in path


def test_postroll_collects_frames_after_trigger(tmp_path: Path) -> None:
    enc = _FakeEncoder()
    rec = _recorder(enc, pre=1.0, post=0.3, tmp=tmp_path)  # ring 10, +3 post frames
    for i in range(10):
        rec.add_frame(_frame(), ts=i * 0.1)  # ts 0.0 .. 0.9
    rec.trigger(track_id=1, ts=0.9)  # deadline 1.2
    for ts in (1.0, 1.1, 1.2):
        rec.add_frame(_frame(), ts=ts)
    rec.close()

    assert len(enc.calls) == 1
    assert enc.calls[0][0] == 13  # 10 pre-roll + 3 post-roll


def test_close_flushes_open_capture(tmp_path: Path) -> None:
    enc = _FakeEncoder()
    rec = _recorder(enc, pre=1.0, post=10.0, tmp=tmp_path)  # long post, never reached
    for i in range(5):
        rec.add_frame(_frame(), ts=i * 0.1)
    rec.trigger(track_id=2, ts=0.4)  # deadline 10.4 — not hit before close
    rec.close()  # must still flush the pending clip

    assert len(enc.calls) == 1
