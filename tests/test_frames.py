"""Unit tests for the pure frame-extraction helpers (pydamon.frames)."""

from __future__ import annotations

import pytest

from pydamon.frames import (
    expected_saved_count,
    frame_filename,
    should_extract,
)


def test_should_extract_stride() -> None:
    assert should_extract(0, 30) is True
    assert should_extract(30, 30) is True
    assert should_extract(15, 30) is False


def test_should_extract_every_one_keeps_all() -> None:
    assert all(should_extract(i, 1) for i in range(5))


def test_should_extract_rejects_bad_stride() -> None:
    with pytest.raises(ValueError):
        should_extract(0, 0)


def test_frame_filename_padding() -> None:
    assert frame_filename("frame", 0) == "frame_00000.jpg"
    assert frame_filename("frame", 42) == "frame_00042.jpg"


def test_frame_filename_custom_prefix_and_ext() -> None:
    assert frame_filename("exam", 7, pad=3, ext="png") == "exam_007.png"


def test_frame_filename_rejects_bad_pad() -> None:
    with pytest.raises(ValueError):
        frame_filename("frame", 1, pad=0)


def test_expected_saved_count_basic() -> None:
    # 100 frames, stride 30 -> indices 0,30,60,90 = 4
    assert expected_saved_count(100, 30, None) == 4


def test_expected_saved_count_capped() -> None:
    assert expected_saved_count(1000, 1, 300) == 300


def test_expected_saved_count_empty() -> None:
    assert expected_saved_count(0, 30, None) == 0
