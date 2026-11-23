"""Pure helpers for tiled device inference.

Manual tiling (no ``sahi`` dependency): cover a frame with overlapping
rectangles, remap per-tile boxes back to full-frame coordinates, and
deduplicate the pooled result with greedy IoU non-maximum suppression.

Everything here is NumPy-only and side-effect-free; the module never
imports a model or touches IO, so it is unit-testable without weights.
"""

from __future__ import annotations

import math

import numpy as np

TileRect = tuple[int, int, int, int]


def tile_rects(
    width: int, height: int, *, rows: int, cols: int, overlap: float
) -> list[TileRect]:
    """Return ``rows*cols`` overlapping tile rectangles covering the frame.

    Tiles are ``(x1, y1, x2, y2)`` in pixel coordinates. Base tile size is
    ``ceil(width/cols) x ceil(height/rows)``; neighbour tiles are offset by
    ``(1 - overlap)`` of that size so adjacent tiles share an ``overlap``
    fraction. The last tile in each row/column is clamped to the frame edge,
    guaranteeing full coverage.
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"frame size must be positive, got {width}x{height}")
    if rows < 1 or cols < 1:
        raise ValueError(f"rows/cols must be >= 1, got rows={rows}, cols={cols}")
    if not 0.0 <= overlap < 1.0:
        raise ValueError(f"overlap must be in [0.0, 1.0), got {overlap}")

    # Tile size and stride chosen so that ``cols`` tiles with stride
    # ``tw * (1 - overlap)`` exactly cover ``width`` (same for rows/height):
    #   (n - 1) * tw * (1 - overlap) + tw = span  ⇒  tw = span / ((n-1)*(1-o) + 1)
    def _tile_size(span: int, n: int) -> int:
        denom = (n - 1) * (1.0 - overlap) + 1.0
        return max(1, min(span, math.ceil(span / denom)))

    tw = _tile_size(width, cols)
    th = _tile_size(height, rows)
    step_x = max(1, int(round(tw * (1.0 - overlap))))
    step_y = max(1, int(round(th * (1.0 - overlap))))

    def _starts(span: int, tile: int, step: int, n: int) -> list[int]:
        # Last tile is pinned to the edge (span - tile) to guarantee full
        # coverage; earlier tiles step by ``step`` from 0, capped so they
        # never exceed the pinned last start.
        last = max(0, span - tile)
        if n == 1:
            return [last]
        out: list[int] = []
        for i in range(n):
            if i == n - 1:
                out.append(last)
            else:
                out.append(min(i * step, last))
        return out

    xs = _starts(width, tw, step_x, cols)
    ys = _starts(height, th, step_y, rows)

    rects: list[TileRect] = []
    for y1 in ys:
        for x1 in xs:
            rects.append((int(x1), int(y1), int(x1 + tw), int(y1 + th)))
    return rects


def remap_boxes(boxes: np.ndarray, offset: tuple[int, int]) -> np.ndarray:
    """Shift ``(N, 4)`` xyxy boxes by ``(ox, oy)`` and return a new array.

    Empty inputs round-trip as shape ``(0, 4)``.
    """
    if boxes.size == 0:
        return np.zeros((0, 4), dtype=np.float64)
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError(f"boxes must be (N, 4), got shape {boxes.shape}")
    ox, oy = float(offset[0]), float(offset[1])
    shifted = boxes.astype(np.float64, copy=True)
    shifted[:, 0] += ox
    shifted[:, 2] += ox
    shifted[:, 1] += oy
    shifted[:, 3] += oy
    return shifted


def nms(boxes: np.ndarray, scores: np.ndarray, *, iou_thresh: float) -> np.ndarray:
    """Greedy IoU non-maximum suppression.

    Returns an int64 array of kept indices into ``boxes``/``scores``, in
    descending score order. Boxes with IoU strictly greater than
    ``iou_thresh`` relative to a higher-scoring box already kept are
    dropped.
    """
    if not 0.0 < iou_thresh <= 1.0:
        raise ValueError(f"iou_thresh must be in (0.0, 1.0], got {iou_thresh}")
    n = int(boxes.shape[0])
    if n == 0:
        return np.zeros((0,), dtype=np.int64)
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError(f"boxes must be (N, 4), got shape {boxes.shape}")
    if scores.shape != (n,):
        raise ValueError(f"scores shape {scores.shape} does not match {n} boxes")

    x1 = boxes[:, 0].astype(np.float64)
    y1 = boxes[:, 1].astype(np.float64)
    x2 = boxes[:, 2].astype(np.float64)
    y2 = boxes[:, 3].astype(np.float64)
    areas = np.clip(x2 - x1, 0.0, None) * np.clip(y2 - y1, 0.0, None)

    order = np.argsort(-scores.astype(np.float64), kind="stable")
    kept: list[int] = []
    suppressed = np.zeros((n,), dtype=bool)
    for idx in order:
        i = int(idx)
        if suppressed[i]:
            continue
        kept.append(i)
        if areas[i] <= 0.0:
            continue
        ix1 = np.maximum(x1[i], x1)
        iy1 = np.maximum(y1[i], y1)
        ix2 = np.minimum(x2[i], x2)
        iy2 = np.minimum(y2[i], y2)
        iw = np.clip(ix2 - ix1, 0.0, None)
        ih = np.clip(iy2 - iy1, 0.0, None)
        inter = iw * ih
        union = areas[i] + areas - inter
        iou = np.where(union > 0.0, inter / np.where(union > 0.0, union, 1.0), 0.0)
        iou[i] = 0.0
        suppressed |= iou > iou_thresh
    return np.asarray(kept, dtype=np.int64)
