"""Pure unit tests for :mod:`pydamon.vision.tiling`."""

from __future__ import annotations

import numpy as np
import pytest

from pydamon.vision.tiling import nms, remap_boxes, tile_rects

# ---------------------------------------------------------------- tile_rects


def test_tile_rects_count_and_coverage() -> None:
    rects = tile_rects(100, 80, rows=2, cols=2, overlap=0.2)
    assert len(rects) == 4
    # Every pixel in the frame must sit inside at least one tile.
    hit = np.zeros((80, 100), dtype=bool)
    for x1, y1, x2, y2 in rects:
        hit[y1:y2, x1:x2] = True
    assert hit.all()


def test_tile_rects_single_tile_is_whole_frame() -> None:
    assert tile_rects(640, 360, rows=1, cols=1, overlap=0.0) == [(0, 0, 640, 360)]


def test_tile_rects_overlap_creates_shared_pixels() -> None:
    rects = tile_rects(200, 100, rows=1, cols=2, overlap=0.5)
    (ax1, _, ax2, _) = rects[0]
    (bx1, _, bx2, _) = rects[1]
    # Non-empty intersection in x at overlap > 0.
    assert min(ax2, bx2) - max(ax1, bx1) > 0


def test_tile_rects_zero_overlap_is_disjoint() -> None:
    rects = tile_rects(200, 100, rows=1, cols=2, overlap=0.0)
    (ax1, _, ax2, _) = rects[0]
    (bx1, _, bx2, _) = rects[1]
    assert ax2 <= bx1 or bx2 <= ax1  # disjoint except possibly sharing an edge


def test_tile_rects_bad_inputs() -> None:
    with pytest.raises(ValueError):
        tile_rects(0, 10, rows=1, cols=1, overlap=0.0)
    with pytest.raises(ValueError):
        tile_rects(10, 10, rows=0, cols=1, overlap=0.0)
    with pytest.raises(ValueError):
        tile_rects(10, 10, rows=1, cols=1, overlap=1.0)


# ---------------------------------------------------------------- remap_boxes


def test_remap_boxes_shifts_by_offset() -> None:
    boxes = np.array([[5.0, 5.0, 15.0, 25.0]], dtype=np.float64)
    out = remap_boxes(boxes, (10, 20))
    np.testing.assert_allclose(out, [[15.0, 25.0, 25.0, 45.0]])


def test_remap_boxes_empty_round_trip() -> None:
    out = remap_boxes(np.zeros((0, 4), dtype=np.float64), (5, 7))
    assert out.shape == (0, 4)


def test_remap_boxes_does_not_mutate_input() -> None:
    boxes = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float64)
    before = boxes.copy()
    _ = remap_boxes(boxes, (10, 10))
    np.testing.assert_array_equal(boxes, before)


def test_remap_boxes_rejects_bad_shape() -> None:
    with pytest.raises(ValueError):
        remap_boxes(np.ones((2, 3), dtype=np.float64), (0, 0))


# ------------------------------------------------------------------------ nms


def test_nms_collapses_duplicates() -> None:
    boxes = np.array(
        [[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0], [100.0, 100.0, 110.0, 110.0]],
        dtype=np.float64,
    )
    scores = np.array([0.5, 0.9, 0.3], dtype=np.float64)
    kept = nms(boxes, scores, iou_thresh=0.5)
    # The duplicate pair collapses to the higher-score one (index 1);
    # the disjoint box (index 2) survives.
    assert set(kept.tolist()) == {1, 2}
    assert kept[0] == 1  # highest score first


def test_nms_keeps_disjoint_boxes() -> None:
    boxes = np.array(
        [[0.0, 0.0, 10.0, 10.0], [50.0, 50.0, 60.0, 60.0]], dtype=np.float64
    )
    scores = np.array([0.5, 0.4], dtype=np.float64)
    kept = nms(boxes, scores, iou_thresh=0.5)
    assert sorted(kept.tolist()) == [0, 1]


def test_nms_empty_input() -> None:
    kept = nms(
        np.zeros((0, 4), dtype=np.float64), np.zeros((0,), dtype=np.float64), iou_thresh=0.5
    )
    assert kept.shape == (0,)


def test_nms_iou_threshold_boundary() -> None:
    # Two boxes with IoU exactly 0.25: a (0..10) and b (5..15) along both axes
    # intersection 5x5=25, union 10*10+10*10-25=175, iou=25/175≈0.1428.
    # Use boxes we can hand-compute: identical = iou 1, offset by half in x
    # gives iou of 1/3.
    boxes = np.array([[0.0, 0.0, 10.0, 10.0], [5.0, 0.0, 15.0, 10.0]], dtype=np.float64)
    scores = np.array([0.9, 0.5], dtype=np.float64)
    # iou = 50 / 150 = 1/3 ≈ 0.333
    kept_strict = nms(boxes, scores, iou_thresh=0.5)  # not suppressed
    assert sorted(kept_strict.tolist()) == [0, 1]
    kept_loose = nms(boxes, scores, iou_thresh=0.3)  # suppressed
    assert kept_loose.tolist() == [0]


def test_nms_bad_inputs() -> None:
    with pytest.raises(ValueError):
        nms(
            np.zeros((1, 4), dtype=np.float64),
            np.zeros((2,), dtype=np.float64),
            iou_thresh=0.5,
        )
    with pytest.raises(ValueError):
        nms(
            np.zeros((1, 4), dtype=np.float64),
            np.zeros((1,), dtype=np.float64),
            iou_thresh=0.0,
        )
