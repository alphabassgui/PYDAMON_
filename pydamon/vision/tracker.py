"""Person tracking via ByteTrack and pure pose→track assembly.

The orchestration class :class:`PersonTracker` is the only thing here
that touches Ultralytics; the matching helpers (:func:`iou_xyxy`,
:func:`align_poses_to_tracks`, :func:`assemble_tracked_students`) are
NumPy-only pure functions so they can be tested without model weights.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from pydamon.analytics.contracts import (
    L_ELBOW,
    L_WRIST,
    R_ELBOW,
    R_WRIST,
    BBox,
    DetectedPhone,
    TrackedStudent,
)
from pydamon.analytics.spatial import torso_scale
from pydamon.config_schema import AppConfig
from pydamon.vision.detector import PoseDetections, YoloDetector

WristObs = tuple[float, float, float] | None


@dataclass(slots=True, frozen=True)
class TrackedPerson:
    """One person track output by ByteTrack at one frame."""

    track_id: int
    bbox: BBox
    score: float


def iou_xyxy(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Intersection-over-union of two axis-aligned boxes in ``(x1,y1,x2,y2)``.

    Returns ``0.0`` when either box has non-positive area or the union is
    empty. Pure — NumPy / math only.
    """
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    aw = max(0.0, ax2 - ax1)
    ah = max(0.0, ay2 - ay1)
    bw = max(0.0, bx2 - bx1)
    bh = max(0.0, by2 - by1)
    area_a = aw * ah
    area_b = bw * bh
    if area_a <= 0.0 or area_b <= 0.0:
        return 0.0
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def align_poses_to_tracks(
    person_boxes: Sequence[BBox],
    pose_boxes: Sequence[BBox],
    *,
    iou_thresh: float,
) -> list[int | None]:
    """Greedy IoU match: for each pose, return the person index or ``None``.

    A pose is left unmatched (``None``) when its best IoU against any
    remaining person box is ``< iou_thresh``. Each person is used at most
    once. Deterministic and pure.
    """
    used: set[int] = set()
    out: list[int | None] = []
    for pb in pose_boxes:
        best_idx: int | None = None
        best_iou = -1.0
        for i, person in enumerate(person_boxes):
            if i in used:
                continue
            iou = iou_xyxy(pb, person)
            if iou > best_iou:
                best_iou = iou
                best_idx = i
        if best_idx is None or best_iou < iou_thresh:
            out.append(None)
        else:
            used.add(best_idx)
            out.append(best_idx)
    return out


def _joint(keypoints: np.ndarray, idx: int, *, pose_conf: float) -> WristObs:
    kp = keypoints[idx]
    conf = float(kp[2])
    if conf < pose_conf:
        return None
    return (float(kp[0]), float(kp[1]), conf)


def _phone_center(bbox: BBox) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return (0.5 * (x1 + x2), 0.5 * (y1 + y2))


@dataclass(slots=True)
class AssembledFrame:
    """Result of :func:`assemble_tracked_students` for one frame."""

    students: list[TrackedStudent]
    phones: list[DetectedPhone]
    left_wrists: list[WristObs]
    right_wrists: list[WristObs]
    torso_scales_px: list[float]


def assemble_tracked_students(
    *,
    tracked_people: Sequence[TrackedPerson],
    pose: PoseDetections,
    phone_boxes: Sequence[BBox],
    phone_scores: Sequence[float],
    frame_idx: int,
    t: float,
    cfg: AppConfig,
) -> AssembledFrame:
    """Build the per-frame analytics payload from tracker + pose + phones.

    Pure (no ultralytics / cv2). Pose skeletons are matched to person
    tracks by max IoU above ``tracking.iou_match_thresh``; unmatched
    skeletons are dropped. Wrist tuples below ``inference.pose_conf``
    become ``None``. ``torso_scale_px`` is computed by **calling**
    :func:`pydamon.analytics.spatial.torso_scale`.
    """
    person_boxes: list[BBox] = [tp.bbox for tp in tracked_people]
    pose_box_list: list[BBox] = [
        (float(b[0]), float(b[1]), float(b[2]), float(b[3])) for b in pose.boxes
    ]
    assignment = align_poses_to_tracks(
        person_boxes,
        pose_box_list,
        iou_thresh=cfg.tracking.iou_match_thresh,
    )

    students: list[TrackedStudent] = []
    left_wrists: list[WristObs] = []
    right_wrists: list[WristObs] = []
    scales: list[float] = []
    pose_conf = cfg.inference.pose_conf
    tau_kp = cfg.keypoints.tau_kp
    ratio = cfg.spatial.torso_scale_bbox_ratio

    for pose_i, person_i in enumerate(assignment):
        if person_i is None:
            continue
        person = tracked_people[person_i]
        kps = pose.keypoints[pose_i]
        students.append(
            TrackedStudent(
                track_id=person.track_id,
                bbox=person.bbox,
                keypoints=kps,
                frame_idx=frame_idx,
                t=t,
                left_elbow=_joint(kps, L_ELBOW, pose_conf=pose_conf),
                right_elbow=_joint(kps, R_ELBOW, pose_conf=pose_conf),
            )
        )
        left_wrists.append(_joint(kps, L_WRIST, pose_conf=pose_conf))
        right_wrists.append(_joint(kps, R_WRIST, pose_conf=pose_conf))
        scales.append(
            torso_scale(kps, person.bbox, tau_kp=tau_kp, torso_scale_bbox_ratio=ratio)
        )

    phones: list[DetectedPhone] = []
    for bbox, score in zip(phone_boxes, phone_scores, strict=True):
        bbox_t: BBox = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
        phones.append(
            DetectedPhone(
                bbox=bbox_t,
                conf=float(score),
                center=_phone_center(bbox_t),
                frame_idx=frame_idx,
                t=t,
            )
        )

    return AssembledFrame(
        students=students,
        phones=phones,
        left_wrists=left_wrists,
        right_wrists=right_wrists,
        torso_scales_px=scales,
    )


class PersonTracker:
    """ByteTrack-backed person tracker (wraps ``model.track(persist=True)``).

    Only this class touches Ultralytics. The ``track_buffer`` from
    ``config.tracking`` is forwarded to ByteTrack; everything else is
    the default ByteTrack config shipped with Ultralytics.
    """

    def __init__(self, detector: YoloDetector, cfg: AppConfig) -> None:
        self._detector = detector
        self._cfg = cfg

    def track(self, frame: np.ndarray) -> list[TrackedPerson]:
        """Run person detection + ByteTrack on one frame, persisting IDs."""
        model = self._detector.object_model
        results = model.track(
            source=frame,
            imgsz=self._cfg.inference.imgsz,
            conf=self._cfg.inference.object_conf,
            device=self._detector.device,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[self._cfg.detection.person_class_id],
            verbose=False,
        )
        return _unpack_tracks(results)


def _unpack_tracks(results: Any) -> list[TrackedPerson]:
    seq = list(results)
    if not seq:
        return []
    res = seq[0]
    boxes = getattr(res, "boxes", None)
    if boxes is None or boxes.id is None or len(boxes) == 0:
        return []
    xyxy = np.asarray(boxes.xyxy.cpu().numpy(), dtype=np.float64)
    scores = np.asarray(boxes.conf.cpu().numpy(), dtype=np.float64)
    ids = np.asarray(boxes.id.cpu().numpy(), dtype=np.int64)
    out: list[TrackedPerson] = []
    for i in range(xyxy.shape[0]):
        bb: BBox = (
            float(xyxy[i, 0]),
            float(xyxy[i, 1]),
            float(xyxy[i, 2]),
            float(xyxy[i, 3]),
        )
        out.append(TrackedPerson(track_id=int(ids[i]), bbox=bb, score=float(scores[i])))
    return out
