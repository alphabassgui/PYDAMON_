"""Headless tests for :class:`pydamon.pipeline.Pipeline`.

No ultralytics / torch / cv2 imports: the detector and tracker are tiny
protocol stand-ins returning synthetic NumPy arrays. These tests prove the
Pipeline wires the existing analytics correctly — they do **not** re-test
the risk formula or the spatial assignment, which have their own suites.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest

from pydamon.analytics.temporal import RiskEngine
from pydamon.config_schema import AppConfig
from pydamon.pipeline import Pipeline
from pydamon.vision.detector import ObjectDetections, PoseDetections
from pydamon.vision.tracker import TrackedPerson
from tests.conftest import COCO_K


def _empty_objects() -> ObjectDetections:
    return ObjectDetections(
        person_boxes=np.zeros((0, 4), dtype=np.float64),
        person_scores=np.zeros((0,), dtype=np.float64),
        phone_boxes=np.zeros((0, 4), dtype=np.float64),
        phone_scores=np.zeros((0,), dtype=np.float64),
    )


def _empty_pose() -> PoseDetections:
    return PoseDetections(
        boxes=np.zeros((0, 4), dtype=np.float64),
        scores=np.zeros((0,), dtype=np.float64),
        keypoints=np.zeros((0, COCO_K, 3), dtype=np.float64),
    )


def _pose_for(
    bboxes: Sequence[tuple[float, float, float, float]],
    wrists: Sequence[tuple[float, float]],
    *,
    kp_conf: float = 0.9,
) -> PoseDetections:
    """Build a PoseDetections with one skeleton per bbox.

    Shoulders are placed inside each bbox so :func:`torso_scale` succeeds,
    the right wrist is placed at the requested ``(x, y)``.
    """
    n = len(bboxes)
    boxes = np.asarray(bboxes, dtype=np.float64)
    scores = np.full((n,), 0.9, dtype=np.float64)
    kps = np.zeros((n, COCO_K, 3), dtype=np.float64)
    for i, (x1, y1, x2, y2) in enumerate(bboxes):
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        shoulder_dx = 0.2 * (x2 - x1)
        # COCO: 5=L_SHOULDER, 6=R_SHOULDER, 9=L_WRIST, 10=R_WRIST.
        kps[i, 5] = (cx - shoulder_dx, cy, kp_conf)
        kps[i, 6] = (cx + shoulder_dx, cy, kp_conf)
        kps[i, 9] = (cx - 0.3 * (x2 - x1), y2 - 0.1 * (y2 - y1), kp_conf)
        wx, wy = wrists[i]
        kps[i, 10] = (wx, wy, kp_conf)
    return PoseDetections(boxes=boxes, scores=scores, keypoints=kps)


class FakeTracker:
    def __init__(self, per_frame: Sequence[Sequence[TrackedPerson]]) -> None:
        self._per_frame = list(per_frame)
        self._i = 0

    def track(self, frame: np.ndarray) -> list[TrackedPerson]:  # noqa: ARG002
        idx = min(self._i, len(self._per_frame) - 1)
        self._i += 1
        return list(self._per_frame[idx])


class FakeDetector:
    def __init__(
        self,
        obj_per_frame: Sequence[ObjectDetections],
        pose_per_frame: Sequence[PoseDetections],
    ) -> None:
        self._obj = list(obj_per_frame)
        self._pose = list(pose_per_frame)
        self._i_obj = 0
        self._i_pose = 0

    def detect_objects(self, frame: np.ndarray) -> ObjectDetections:  # noqa: ARG002
        i = min(self._i_obj, len(self._obj) - 1)
        self._i_obj += 1
        return self._obj[i]

    def detect_pose(self, frame: np.ndarray) -> PoseDetections:  # noqa: ARG002
        i = min(self._i_pose, len(self._pose) - 1)
        self._i_pose += 1
        return self._pose[i]


def _make_pipeline(
    cfg: AppConfig,
    detector: FakeDetector,
    tracker: FakeTracker,
) -> Pipeline:
    engine = RiskEngine(cfg.temporal, cfg.eviction, tau_prox=cfg.spatial.tau_prox)
    return Pipeline(detector=detector, tracker=tracker, risk_engine=engine, cfg=cfg)


def _dummy_frame() -> np.ndarray:
    return np.zeros((16, 16, 3), dtype=np.uint8)


# ----------------------------------------------------------------- tests


def test_step_returns_one_status_per_tracked_student(cfg: AppConfig) -> None:
    bbox_a = (10.0, 10.0, 110.0, 210.0)
    bbox_b = (300.0, 20.0, 400.0, 220.0)
    tracked = [
        TrackedPerson(track_id=1, bbox=bbox_a, score=0.9),
        TrackedPerson(track_id=2, bbox=bbox_b, score=0.9),
    ]
    pose = _pose_for([bbox_a, bbox_b], wrists=[(60.0, 190.0), (350.0, 200.0)])

    detector = FakeDetector([_empty_objects()], [pose])
    tracker = FakeTracker([tracked])
    pipeline = _make_pipeline(cfg, detector, tracker)

    out = pipeline.step(_dummy_frame(), dt=0.0, now=0.0, frame_idx=0)

    assert len(out.statuses) == 2
    assert set(out.tracked.keys()) == {1, 2}
    for status in out.statuses:
        assert status.state == "NORMAL"
        assert status.risk == pytest.approx(0.0)


def test_risk_rises_when_phone_is_near_wrist_over_time(cfg: AppConfig) -> None:
    bbox = (10.0, 10.0, 110.0, 210.0)
    wrist = (60.0, 190.0)
    tracked = [TrackedPerson(track_id=1, bbox=bbox, score=0.9)]
    pose = _pose_for([bbox], wrists=[wrist])

    # Phone bbox tightly centered on the wrist.
    phone_box = np.array(
        [[wrist[0] - 5.0, wrist[1] - 5.0, wrist[0] + 5.0, wrist[1] + 5.0]],
        dtype=np.float64,
    )
    obj = ObjectDetections(
        person_boxes=np.zeros((0, 4), dtype=np.float64),
        person_scores=np.zeros((0,), dtype=np.float64),
        phone_boxes=phone_box,
        phone_scores=np.array([0.95], dtype=np.float64),
    )

    # Same detections replayed each tick (FakeDetector/Tracker clamp index).
    detector = FakeDetector([obj], [pose])
    tracker = FakeTracker([tracked])
    pipeline = _make_pipeline(cfg, detector, tracker)

    dt = 0.1
    final = None
    for i in range(30):
        final = pipeline.step(
            _dummy_frame(), dt=dt, now=i * dt, frame_idx=i
        )

    assert final is not None
    assert len(final.statuses) == 1
    status = final.statuses[0]
    assert status.track_id == 1
    assert status.risk > cfg.temporal.enter_review
    assert status.state in {"REVIEW", "CHEATING_RISK"}


def test_risk_decays_for_student_without_phone(cfg: AppConfig) -> None:
    bbox = (10.0, 10.0, 110.0, 210.0)
    wrist = (60.0, 190.0)
    tracked = [TrackedPerson(track_id=1, bbox=bbox, score=0.9)]
    pose = _pose_for([bbox], wrists=[wrist])

    phone_box = np.array(
        [[wrist[0] - 5.0, wrist[1] - 5.0, wrist[0] + 5.0, wrist[1] + 5.0]],
        dtype=np.float64,
    )
    obj_with_phone = ObjectDetections(
        person_boxes=np.zeros((0, 4), dtype=np.float64),
        person_scores=np.zeros((0,), dtype=np.float64),
        phone_boxes=phone_box,
        phone_scores=np.array([0.95], dtype=np.float64),
    )

    # Prime risk, then remove phone for the remaining frames.
    prime_ticks = 20
    decay_ticks = 20
    obj_seq = [obj_with_phone] * prime_ticks + [_empty_objects()] * decay_ticks
    pose_seq = [pose] * (prime_ticks + decay_ticks)
    detector = FakeDetector(obj_seq, pose_seq)
    tracker = FakeTracker([tracked])
    pipeline = _make_pipeline(cfg, detector, tracker)

    dt = 0.1
    for i in range(prime_ticks):
        pipeline.step(_dummy_frame(), dt=dt, now=i * dt, frame_idx=i)

    primed = pipeline.step(
        _dummy_frame(), dt=dt, now=prime_ticks * dt, frame_idx=prime_ticks
    )
    primed_risk = primed.statuses[0].risk
    assert primed_risk > 0.0

    later = None
    for i in range(1, decay_ticks):
        later = pipeline.step(
            _dummy_frame(),
            dt=dt,
            now=(prime_ticks + i) * dt,
            frame_idx=prime_ticks + i,
        )
    assert later is not None
    assert later.statuses[0].risk < primed_risk


def test_stale_tracks_evicted_after_window(cfg: AppConfig) -> None:
    bbox = (10.0, 10.0, 110.0, 210.0)
    wrist = (60.0, 190.0)
    tracked_present = [TrackedPerson(track_id=42, bbox=bbox, score=0.9)]
    pose_present = _pose_for([bbox], wrists=[wrist])

    # First frame: track is present. Later frames: tracker returns [].
    tracker = FakeTracker(
        [tracked_present] + [[]] * 3
    )
    detector = FakeDetector(
        [_empty_objects()] * 4,
        [pose_present] + [_empty_pose()] * 3,
    )
    pipeline = _make_pipeline(cfg, detector, tracker)

    first = pipeline.step(_dummy_frame(), dt=0.0, now=0.0, frame_idx=0)
    assert any(s.track_id == 42 for s in first.statuses)

    # One tick just after seeing it (inside window) — still present.
    still = pipeline.step(_dummy_frame(), dt=1.0, now=1.0, frame_idx=1)
    assert any(s.track_id == 42 for s in still.statuses)

    # Jump well past stale_track_seconds; engine evicts after update() runs.
    beyond = cfg.eviction.stale_track_seconds + 5.0
    pipeline.step(_dummy_frame(), dt=beyond - 1.0, now=beyond, frame_idx=2)
    after = pipeline.step(
        _dummy_frame(), dt=0.0, now=beyond + 0.1, frame_idx=3
    )
    assert all(s.track_id != 42 for s in after.statuses)
