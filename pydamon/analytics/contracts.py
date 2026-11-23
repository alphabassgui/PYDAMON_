"""Data contracts for the analytics pipeline.

The three dataclasses here are the **only** types that cross the boundary
between vision/ingestion and the pure logic in :mod:`.spatial` and
:mod:`.temporal`. Keeping display strings out of the state enum lets any UI
format labels without feeding them back into the engine.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

# COCO 17-keypoint indices used by Ultralytics YOLO pose models.
NOSE: int = 0
L_EYE: int = 1
R_EYE: int = 2
L_EAR: int = 3
R_EAR: int = 4
L_SHOULDER: int = 5
R_SHOULDER: int = 6
L_ELBOW: int = 7
R_ELBOW: int = 8
L_WRIST: int = 9
R_WRIST: int = 10
L_HIP: int = 11
R_HIP: int = 12

# Internal state (never shown to users — UI translates to display strings).
State = Literal["NORMAL", "REVIEW", "CHEATING_RISK"]

# Why a track is non-NORMAL — surfaced to the HUD callout and /ws payload.
# ``NONE`` is used while a track is NORMAL (no active reason).
Reason = Literal["NONE", "DEVICE", "LOOKING_AROUND"]

# Bounding box: (x1, y1, x2, y2) in pixels, top-left origin.
BBox = tuple[float, float, float, float]


@dataclass(slots=True)
class TrackedStudent:
    """A single tracked person with pose keypoints at one frame."""

    track_id: int
    bbox: BBox
    keypoints: np.ndarray  # shape (K, 3): columns are x, y, conf
    frame_idx: int
    t: float  # seconds since start-of-stream
    left_elbow: tuple[float, float, float] | None = None
    right_elbow: tuple[float, float, float] | None = None


@dataclass(slots=True)
class DetectedPhone:
    """A monitored-device detection at one frame (a phone or a laptop)."""

    bbox: BBox
    conf: float
    center: tuple[float, float]
    frame_idx: int
    t: float
    kind: Literal["phone", "laptop"] = "phone"


@dataclass(slots=True)
class StudentRiskStatus:
    """Per-student risk snapshot emitted by the temporal engine each tick."""

    track_id: int
    risk: float  # clamped to [0, 100]
    state: State
    last_seen_t: float
    reason: Reason = "NONE"
