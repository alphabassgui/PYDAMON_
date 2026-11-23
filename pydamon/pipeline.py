"""Per-frame orchestration for PYDAMON_.

:class:`Pipeline` owns the exact call order (track → detect → pose → assemble
→ assign → risk update) and wires the per-track inputs the stateful
:class:`~pydamon.analytics.temporal.RiskEngine` already expects. It is pure
Python + NumPy: no OpenCV, no torch, no window loop. Detector and tracker
are injected so tests can substitute fakes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from pydamon.analytics.contracts import (
    DetectedPhone,
    StudentRiskStatus,
    TrackedStudent,
)
from pydamon.analytics.head import looking_away_magnitude
from pydamon.analytics.spatial import assign_devices
from pydamon.analytics.temporal import PhoneSignal, RiskEngine
from pydamon.config_schema import AppConfig
from pydamon.vision.detector import PoseDetections
from pydamon.vision.tiling import nms, remap_boxes, tile_rects
from pydamon.vision.tracker import TrackedObjects, assemble_tracked_students


class DetectorLike(Protocol):
    def detect_pose(self, frame: np.ndarray) -> PoseDetections: ...

    def detect_devices(
        self, crop: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, list[str]]: ...


class TrackerLike(Protocol):
    def track(self, frame: np.ndarray) -> TrackedObjects: ...


@dataclass(slots=True)
class PipelineOutput:
    """Everything one :meth:`Pipeline.step` produces."""

    statuses: list[StudentRiskStatus]
    tracked: dict[int, TrackedStudent]
    phone_by_track: dict[int, DetectedPhone]
    devices: list[DetectedPhone]  # every detected device this frame (for the HUD)


@dataclass(slots=True)
class _StepCache:
    """Last heavy-inference result, reused on strided (skipped) frames."""

    assignments: dict[int, PhoneSignal]
    phone_by_track: dict[int, DetectedPhone]
    tracked: dict[int, TrackedStudent]
    present_track_ids: set[int]
    wrists_observed: dict[int, bool]
    head_signals: dict[int, float]
    devices: list[DetectedPhone]


class Pipeline:
    """Wires vision + spatial + temporal stages into one per-frame step.

    Stateless itself — the only state is the injected :class:`RiskEngine`.
    """

    def __init__(
        self,
        *,
        detector: DetectorLike,
        tracker: TrackerLike,
        risk_engine: RiskEngine,
        cfg: AppConfig,
    ) -> None:
        self._detector = detector
        self._tracker = tracker
        self._risk_engine = risk_engine
        self._cfg = cfg
        self._stride = int(cfg.inference.detect_every_n)
        self._tick = 0
        self._cache: _StepCache | None = None

    def step(
        self,
        frame: np.ndarray,
        *,
        dt: float,
        now: float,
        frame_idx: int,
    ) -> PipelineOutput:
        # Heavy inference runs every ``detect_every_n`` frames; between those,
        # the last detections are reused while risk still integrates each frame.
        run_detect = self._cache is None or self._tick % self._stride == 0
        self._tick += 1
        if run_detect:
            self._cache = self._detect(frame, frame_idx=frame_idx, now=now)
        cache = self._cache
        assert cache is not None  # run_detect is True whenever cache is None

        snapshot = self._risk_engine.update(
            now_t=now,
            dt=dt,
            assignments=cache.assignments,
            present_track_ids=cache.present_track_ids,
            wrists_observed=cache.wrists_observed,
            head_signals=cache.head_signals,
        )
        return PipelineOutput(
            statuses=list(snapshot.values()),
            tracked=cache.tracked,
            phone_by_track=cache.phone_by_track,
            devices=cache.devices,
        )

    def _detect(
        self, frame: np.ndarray, *, frame_idx: int, now: float
    ) -> _StepCache:
        tracked = self._tracker.track(frame)
        if self._cfg.inference.tiling.enabled:
            tracked = self._apply_tiled_devices(frame, tracked)
        pose = self._detector.detect_pose(frame)

        phone_boxes = [
            (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
            for b in tracked.phone_boxes
        ]
        phone_scores = [float(s) for s in tracked.phone_scores]

        assembled = assemble_tracked_students(
            tracked_people=tracked.people,
            pose=pose,
            phone_boxes=phone_boxes,
            phone_scores=phone_scores,
            phone_kinds=tracked.phone_kinds,
            frame_idx=frame_idx,
            t=now,
            cfg=self._cfg,
        )

        # Presence-based: a device near a student (not only at the wrist) starts
        # risk, attributed to the nearest student.
        device_assignments = assign_devices(
            assembled.students,
            assembled.phones,
            tau_presence=self._cfg.spatial.tau_presence,
            tau_kp=self._cfg.keypoints.tau_kp,
            torso_scale_bbox_ratio=self._cfg.spatial.torso_scale_bbox_ratio,
        )

        # Strongest (smallest normalized distance) device per track, mirrored
        # into phone_by_track for the HUD vector/callout.
        assignments: dict[int, PhoneSignal] = {}
        phone_by_track: dict[int, DetectedPhone] = {}
        for da in device_assignments:
            existing = assignments.get(da.track_id)
            if existing is None or da.d_pres < existing.d_norm:
                assignments[da.track_id] = PhoneSignal(
                    d_norm=da.d_pres, c_phone=da.c_device
                )
                phone_by_track[da.track_id] = assembled.phones[da.device_idx]

        present_track_ids = {s.track_id for s in assembled.students}
        wrists_observed: dict[int, bool] = {}
        for student, lw, rw in zip(
            assembled.students,
            assembled.left_wrists,
            assembled.right_wrists,
            strict=True,
        ):
            wrists_observed[student.track_id] = lw is not None or rw is not None

        tau_kp = self._cfg.keypoints.tau_kp
        tau_yaw = self._cfg.head.tau_yaw
        head_signals: dict[int, float] = {
            s.track_id: looking_away_magnitude(
                s.keypoints, tau_kp=tau_kp, tau_yaw=tau_yaw
            )
            for s in assembled.students
        }

        return _StepCache(
            assignments=assignments,
            phone_by_track=phone_by_track,
            devices=assembled.phones,
            tracked={s.track_id: s for s in assembled.students},
            present_track_ids=present_track_ids,
            wrists_observed=wrists_observed,
            head_signals=head_signals,
        )

    def _apply_tiled_devices(
        self, frame: np.ndarray, tracked: TrackedObjects
    ) -> TrackedObjects:
        """Rerun the object model over overlapping tiles and replace devices.

        Persons and their ByteTrack IDs are preserved verbatim; only the
        ``phone_*`` fields of ``tracked`` are rebuilt from the tiled pass
        after NMS-merging across tiles.
        """
        t_cfg = self._cfg.inference.tiling
        h, w = int(frame.shape[0]), int(frame.shape[1])
        rects = tile_rects(w, h, rows=t_cfg.rows, cols=t_cfg.cols, overlap=t_cfg.overlap)

        pooled_boxes: list[np.ndarray] = []
        pooled_scores: list[np.ndarray] = []
        pooled_kinds: list[str] = []
        for x1, y1, x2, y2 in rects:
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            boxes, scores, kinds = self._detector.detect_devices(crop)
            if boxes.shape[0] == 0:
                continue
            pooled_boxes.append(remap_boxes(boxes, (x1, y1)))
            pooled_scores.append(scores)
            pooled_kinds.extend(kinds)

        if not pooled_boxes:
            return TrackedObjects(
                people=tracked.people,
                phone_boxes=np.zeros((0, 4), dtype=np.float64),
                phone_scores=np.zeros((0,), dtype=np.float64),
                phone_kinds=[],
            )

        all_boxes = np.concatenate(pooled_boxes, axis=0)
        all_scores = np.concatenate(pooled_scores, axis=0)
        keep = nms(all_boxes, all_scores, iou_thresh=t_cfg.nms_iou)
        kept_kinds = [pooled_kinds[int(i)] for i in keep]
        return TrackedObjects(
            people=tracked.people,
            phone_boxes=all_boxes[keep],
            phone_scores=all_scores[keep],
            phone_kinds=kept_kinds,
        )
