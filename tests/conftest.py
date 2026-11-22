"""Shared test fixtures for PYDAMON_ Slice 1.

Keeps pose-array construction and config loading out of individual test files
so each test reads as "set up / act / assert".
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pydamon.analytics.contracts import (
    L_SHOULDER,
    L_WRIST,
    R_SHOULDER,
    R_WRIST,
    DetectedPhone,
    TrackedStudent,
)
from pydamon.config_schema import AppConfig, load_config

COCO_K = 17
REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def cfg() -> AppConfig:
    return load_config(REPO_ROOT / "config" / "default.yaml")


def make_keypoints(
    *,
    l_shoulder: tuple[float, float, float] = (0.0, 0.0, 0.0),
    r_shoulder: tuple[float, float, float] = (0.0, 0.0, 0.0),
    l_wrist: tuple[float, float, float] = (0.0, 0.0, 0.0),
    r_wrist: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    kp = np.zeros((COCO_K, 3), dtype=np.float64)
    kp[L_SHOULDER] = l_shoulder
    kp[R_SHOULDER] = r_shoulder
    kp[L_WRIST] = l_wrist
    kp[R_WRIST] = r_wrist
    return kp


def make_student(
    *,
    track_id: int,
    bbox: tuple[float, float, float, float],
    keypoints: np.ndarray,
    t: float = 0.0,
    frame_idx: int = 0,
) -> TrackedStudent:
    return TrackedStudent(
        track_id=track_id,
        bbox=bbox,
        keypoints=keypoints,
        frame_idx=frame_idx,
        t=t,
    )


def make_phone(
    *,
    center: tuple[float, float],
    conf: float = 0.9,
    t: float = 0.0,
    frame_idx: int = 0,
) -> DetectedPhone:
    cx, cy = center
    return DetectedPhone(
        bbox=(cx - 10.0, cy - 10.0, cx + 10.0, cy + 10.0),
        conf=conf,
        center=(cx, cy),
        frame_idx=frame_idx,
        t=t,
    )
