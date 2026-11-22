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
from pydamon.analytics.spatial import assign_phones
from pydamon.analytics.temporal import PhoneSignal, RiskEngine
from pydamon.config_schema import AppConfig
from pydamon.vision.detector import ObjectDetections, PoseDetections
from pydamon.vision.tracker import TrackedPerson, assemble_tracked_students


class DetectorLike(Protocol):
    def detect_objects(self, frame: np.ndarray) -> ObjectDetections: ...
    def detect_pose(self, frame: np.ndarray) -> PoseDetections: ...


class TrackerLike(Protocol):
    def track(self, frame: np.ndarray) -> list[TrackedPerson]: ...


@dataclass(slots=True)
class PipelineOutput:
    """Everything one :meth:`Pipeline.step` produces."""

    statuses: list[StudentRiskStatus]
    tracked: dict[int, TrackedStudent]
    phone_by_track: dict[int, DetectedPhone]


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

    def step(
        self,
        frame: np.ndarray,
        *,
        dt: float,
        now: float,
        frame_idx: int,
    ) -> PipelineOutput:
        tracked_people = self._tracker.track(frame)
        obj = self._detector.detect_objects(frame)
        pose = self._detector.detect_pose(frame)

        phone_boxes = [
            (float(b[0]), float(b[1]), float(b[2]), float(b[3])) for b in obj.phone_boxes
        ]
        phone_scores = [float(s) for s in obj.phone_scores]

        assembled = assemble_tracked_students(
            tracked_people=tracked_people,
            pose=pose,
            phone_boxes=phone_boxes,
            phone_scores=phone_scores,
            frame_idx=frame_idx,
            t=now,
            cfg=self._cfg,
        )

        result = assign_phones(
            assembled.students,
            assembled.phones,
            tau_kp=self._cfg.keypoints.tau_kp,
            tau_prox=self._cfg.spatial.tau_prox,
            torso_scale_bbox_ratio=self._cfg.spatial.torso_scale_bbox_ratio,
        )

        # Strongest (smallest d_norm) signal per track, mirrored into
        # phone_by_track for the HUD.
        assignments: dict[int, PhoneSignal] = {}
        phone_by_track: dict[int, DetectedPhone] = {}
        for pa in result.assignments:
            existing = assignments.get(pa.track_id)
            if existing is None or pa.d_norm < existing.d_norm:
                assignments[pa.track_id] = PhoneSignal(
                    d_norm=pa.d_norm, c_phone=pa.c_phone
                )
                phone_by_track[pa.track_id] = assembled.phones[pa.phone_idx]

        present_track_ids = {s.track_id for s in assembled.students}
        wrists_observed: dict[int, bool] = {}
        for student, lw, rw in zip(
            assembled.students,
            assembled.left_wrists,
            assembled.right_wrists,
            strict=True,
        ):
            wrists_observed[student.track_id] = lw is not None or rw is not None

        snapshot = self._risk_engine.update(
            now_t=now,
            dt=dt,
            assignments=assignments,
            present_track_ids=present_track_ids,
            wrists_observed=wrists_observed,
        )

        return PipelineOutput(
            statuses=list(snapshot.values()),
            tracked={s.track_id: s for s in assembled.students},
            phone_by_track=phone_by_track,
        )
