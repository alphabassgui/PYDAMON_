"""Pure spatial assignment of devices (phones / laptops) to students.

Zero OpenCV / UI / IO imports. Everything is NumPy plus dataclasses.

Two association strategies live here:

* :func:`assign_devices` — **presence-based** (the hot-path default). A device
  is attributed to the nearest student by point-to-bbox distance, normalized
  by that student's torso scale, within ``tau_presence``. No wrist is
  required, so risk starts as soon as a phone/laptop appears near a student.
  This is the owner-chosen behaviour (2026-11) that supersedes the original
  wrist-first invariant.
* :func:`assign_phones` — the original **wrist-first** strategy (each phone to
  the nearest eligible wrist within ``tau_prox``), retained as a utility and
  for the wrist-vector math; no longer on the risk hot path.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from pydamon.analytics.contracts import (
    L_SHOULDER,
    L_WRIST,
    R_SHOULDER,
    R_WRIST,
    BBox,
    DetectedPhone,
    TrackedStudent,
)

WristSide = Literal["L", "R"]


@dataclass(slots=True, frozen=True)
class PhoneAssignment:
    """One phone assigned to one wrist on one student."""

    phone_idx: int
    track_id: int
    wrist_side: WristSide
    d_norm: float
    c_phone: float


@dataclass(slots=True)
class AssignmentResult:
    """Output of :func:`assign_phones`."""

    assignments: list[PhoneAssignment] = field(default_factory=list)
    unassigned: list[int] = field(default_factory=list)  # phone indices


def torso_scale(
    keypoints: np.ndarray,
    bbox: BBox,
    *,
    tau_kp: float,
    torso_scale_bbox_ratio: float,
) -> float:
    """Return ``S_i`` — the per-student torso scale used to normalize distances.

    ``S_i = max(shoulder_width, torso_scale_bbox_ratio * bbox_height)``.
    The shoulder-width term is only used when both shoulder keypoints have
    confidence ``>= tau_kp``; otherwise we fall back to the bbox-ratio term.
    """
    x1, y1, x2, y2 = bbox
    bbox_h = max(0.0, float(y2 - y1))
    fallback = torso_scale_bbox_ratio * bbox_h

    ls = keypoints[L_SHOULDER]
    rs = keypoints[R_SHOULDER]
    if float(ls[2]) >= tau_kp and float(rs[2]) >= tau_kp:
        dx = float(ls[0]) - float(rs[0])
        dy = float(ls[1]) - float(rs[1])
        shoulder_w = math.hypot(dx, dy)
        return max(shoulder_w, fallback)
    return fallback


def d_norm(wrist_xy: tuple[float, float], phone_center: tuple[float, float], scale: float) -> float:
    """Return ``||wrist - phone_center|| / scale`` (inf if scale is non-positive)."""
    if scale <= 0.0:
        return math.inf
    dx = wrist_xy[0] - phone_center[0]
    dy = wrist_xy[1] - phone_center[1]
    return math.hypot(dx, dy) / scale


def _eligible_wrists(
    students: Sequence[TrackedStudent], tau_kp: float
) -> list[tuple[int, WristSide, tuple[float, float]]]:
    """Return ``(track_id, side, (x, y))`` for every wrist with conf >= tau_kp."""
    out: list[tuple[int, WristSide, tuple[float, float]]] = []
    for s in students:
        kp = s.keypoints
        lw = kp[L_WRIST]
        rw = kp[R_WRIST]
        if float(lw[2]) >= tau_kp:
            out.append((s.track_id, "L", (float(lw[0]), float(lw[1]))))
        if float(rw[2]) >= tau_kp:
            out.append((s.track_id, "R", (float(rw[0]), float(rw[1]))))
    return out


@dataclass(slots=True, frozen=True)
class DeviceAssignment:
    """One device attributed to one student by body proximity (no wrist)."""

    device_idx: int
    track_id: int
    d_pres: float  # point-to-bbox distance, normalized by torso scale
    c_device: float


def point_to_bbox_distance(point: tuple[float, float], bbox: BBox) -> float:
    """Euclidean distance from a point to an axis-aligned box (0 if inside)."""
    px, py = point
    x1, y1, x2, y2 = bbox
    dx = max(x1 - px, 0.0, px - x2)
    dy = max(y1 - py, 0.0, py - y2)
    return math.hypot(dx, dy)


def assign_devices(
    students: Sequence[TrackedStudent],
    devices: Sequence[DetectedPhone],
    *,
    tau_presence: float,
    tau_kp: float,
    torso_scale_bbox_ratio: float,
) -> list[DeviceAssignment]:
    """Attribute each device to the nearest student within ``tau_presence``.

    Presence-based: distance is from the device centre to the student's
    bounding box (0 when the device sits inside it), normalized by the
    student's torso scale so front/back rows are judged fairly. A device
    whose nearest normalized distance exceeds ``tau_presence`` is dropped.
    Pure and deterministic. No wrist keypoint is required.
    """
    scales: dict[int, float] = {
        s.track_id: torso_scale(
            s.keypoints,
            s.bbox,
            tau_kp=tau_kp,
            torso_scale_bbox_ratio=torso_scale_bbox_ratio,
        )
        for s in students
    }
    out: list[DeviceAssignment] = []
    for d_idx, device in enumerate(devices):
        best: tuple[float, int] | None = None
        for s in students:
            scale = scales.get(s.track_id, 0.0)
            if scale <= 0.0:
                continue
            d_pres = point_to_bbox_distance(device.center, s.bbox) / scale
            if best is None or d_pres < best[0]:
                best = (d_pres, s.track_id)
        if best is None or best[0] > tau_presence:
            continue
        out.append(
            DeviceAssignment(
                device_idx=d_idx,
                track_id=best[1],
                d_pres=best[0],
                c_device=float(device.conf),
            )
        )
    return out


def assign_phones(
    students: Sequence[TrackedStudent],
    phones: Sequence[DetectedPhone],
    *,
    tau_kp: float,
    tau_prox: float,
    torso_scale_bbox_ratio: float,
) -> AssignmentResult:
    """Assign each phone to its nearest eligible wrist within ``tau_prox``.

    Pure function. Deterministic. ``unassigned_device`` is produced whenever
    the per-phone minimum ``d_norm`` is ``> tau_prox`` or no wrist is eligible.
    """
    scales: dict[int, float] = {
        s.track_id: torso_scale(
            s.keypoints,
            s.bbox,
            tau_kp=tau_kp,
            torso_scale_bbox_ratio=torso_scale_bbox_ratio,
        )
        for s in students
    }
    wrists = _eligible_wrists(students, tau_kp)

    result = AssignmentResult()
    for p_idx, phone in enumerate(phones):
        best: tuple[float, int, WristSide] | None = None
        for track_id, side, xy in wrists:
            scale = scales.get(track_id, 0.0)
            dn = d_norm(xy, phone.center, scale)
            if best is None or dn < best[0]:
                best = (dn, track_id, side)
        if best is None or best[0] > tau_prox:
            result.unassigned.append(p_idx)
        else:
            dn, tid, side = best
            result.assignments.append(
                PhoneAssignment(
                    phone_idx=p_idx,
                    track_id=tid,
                    wrist_side=side,
                    d_norm=dn,
                    c_phone=float(phone.conf),
                )
            )
    return result
