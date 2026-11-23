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
from pydamon.vision.detector import PoseDetections
from pydamon.vision.tracker import TrackedObjects, TrackedPerson
from tests.conftest import COCO_K


def _empty_pose() -> PoseDetections:
    return PoseDetections(
        boxes=np.zeros((0, 4), dtype=np.float64),
        scores=np.zeros((0,), dtype=np.float64),
        keypoints=np.zeros((0, COCO_K, 3), dtype=np.float64),
    )


def _objs(
    people: Sequence[TrackedPerson],
    phone_boxes: Sequence[tuple[float, float, float, float]] | None = None,
    phone_scores: Sequence[float] | None = None,
    phone_kinds: Sequence[str] | None = None,
) -> TrackedObjects:
    """Build a TrackedObjects for one frame (persons + optional devices)."""
    pb = (
        np.zeros((0, 4), dtype=np.float64)
        if not phone_boxes
        else np.asarray(phone_boxes, dtype=np.float64)
    )
    ps = (
        np.zeros((0,), dtype=np.float64)
        if not phone_scores
        else np.asarray(phone_scores, dtype=np.float64)
    )
    kinds = list(phone_kinds) if phone_kinds is not None else ["phone"] * int(pb.shape[0])
    return TrackedObjects(
        people=list(people), phone_boxes=pb, phone_scores=ps, phone_kinds=kinds
    )


def _phone_on(wrist: tuple[float, float]) -> tuple[float, float, float, float]:
    """A tight phone box centred on a wrist."""
    return (wrist[0] - 5.0, wrist[1] - 5.0, wrist[0] + 5.0, wrist[1] + 5.0)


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
    def __init__(self, per_frame: Sequence[TrackedObjects]) -> None:
        self._per_frame = list(per_frame)
        self._i = 0

    def track(self, frame: np.ndarray) -> TrackedObjects:  # noqa: ARG002
        idx = min(self._i, len(self._per_frame) - 1)
        self._i += 1
        return self._per_frame[idx]


class FakeDetector:
    def __init__(
        self,
        pose_per_frame: Sequence[PoseDetections],
        *,
        devices_per_tile: Sequence[tuple[np.ndarray, np.ndarray, list[str]]] | None = None,
    ) -> None:
        self._pose = list(pose_per_frame)
        self._i_pose = 0
        self._devices = list(devices_per_tile) if devices_per_tile is not None else []
        self._i_devices = 0

    def detect_pose(self, frame: np.ndarray) -> PoseDetections:  # noqa: ARG002
        i = min(self._i_pose, len(self._pose) - 1)
        self._i_pose += 1
        return self._pose[i]

    def detect_devices(
        self, crop: np.ndarray  # noqa: ARG002
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        if not self._devices:
            return (
                np.zeros((0, 4), dtype=np.float64),
                np.zeros((0,), dtype=np.float64),
                [],
            )
        i = min(self._i_devices, len(self._devices) - 1)
        self._i_devices += 1
        return self._devices[i]


def _with_stride(cfg: AppConfig, stride: int) -> AppConfig:
    inf = cfg.inference.model_copy(update={"detect_every_n": stride})
    return cfg.model_copy(update={"inference": inf})


def _make_pipeline(
    cfg: AppConfig,
    detector: FakeDetector,
    tracker: FakeTracker,
    *,
    stride: int = 1,
) -> Pipeline:
    # Default to stride=1 so the risk-logic tests see one detection per step,
    # regardless of the shipped default in config/default.yaml.
    cfg = _with_stride(cfg, stride)
    engine = RiskEngine(cfg.temporal, cfg.eviction, tau_prox=cfg.spatial.tau_presence)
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

    detector = FakeDetector([pose])
    tracker = FakeTracker([_objs(tracked)])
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

    # Phone bbox tightly centered on the wrist, carried by the tracker now.
    objs = _objs(tracked, [_phone_on(wrist)], [0.95])
    detector = FakeDetector([pose])
    tracker = FakeTracker([objs])
    pipeline = _make_pipeline(cfg, detector, tracker)

    dt = 0.1
    final = None
    for i in range(30):
        final = pipeline.step(_dummy_frame(), dt=dt, now=i * dt, frame_idx=i)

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

    # Prime risk, then remove the phone for the remaining frames.
    prime_ticks = 20
    decay_ticks = 20
    with_phone = _objs(tracked, [_phone_on(wrist)], [0.95])
    without_phone = _objs(tracked)
    objs_seq = [with_phone] * prime_ticks + [without_phone] * decay_ticks
    pose_seq = [pose] * (prime_ticks + decay_ticks)
    detector = FakeDetector(pose_seq)
    tracker = FakeTracker(objs_seq)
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


class _CountingTracker(FakeTracker):
    def __init__(self, per_frame: Sequence[TrackedObjects]) -> None:
        super().__init__(per_frame)
        self.calls = 0

    def track(self, frame: np.ndarray) -> TrackedObjects:
        self.calls += 1
        return super().track(frame)


class _CountingDetector(FakeDetector):
    def __init__(self, pose_per_frame: Sequence[PoseDetections]) -> None:
        super().__init__(pose_per_frame)
        self.pose_calls = 0

    def detect_pose(self, frame: np.ndarray) -> PoseDetections:
        self.pose_calls += 1
        return super().detect_pose(frame)


def test_striding_runs_detection_every_n_frames_but_updates_risk_each_frame(
    cfg: AppConfig,
) -> None:
    bbox = (10.0, 10.0, 110.0, 210.0)
    wrist = (60.0, 190.0)
    tracked = [TrackedPerson(track_id=1, bbox=bbox, score=0.9)]
    pose = _pose_for([bbox], wrists=[wrist])
    objs = _objs(tracked, [_phone_on(wrist)], [0.95])

    tracker = _CountingTracker([objs])
    detector = _CountingDetector([pose])
    pipeline = _make_pipeline(cfg, detector, tracker, stride=2)

    dt = 0.1
    outs = [
        pipeline.step(_dummy_frame(), dt=dt, now=i * dt, frame_idx=i) for i in range(4)
    ]

    # With stride=2, heavy inference runs on frames 0 and 2 only.
    assert tracker.calls == 2
    assert detector.pose_calls == 2
    # But risk still integrates every frame (cached assignment reused between).
    assert outs[0].statuses[0].risk < outs[-1].statuses[0].risk
    assert outs[-1].statuses[0].risk > 0.0


def test_tiling_replaces_tracker_devices_with_merged_tile_detections(
    cfg: AppConfig,
) -> None:
    # Frame is large enough that 2x2 tiles with 0.2 overlap are well-defined.
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    bbox = (10.0, 10.0, 110.0, 190.0)
    wrist = (60.0, 170.0)
    tracked = [TrackedPerson(track_id=1, bbox=bbox, score=0.9)]
    pose = _pose_for([bbox], wrists=[wrist])

    # The tracker's single-pass misses the phone; tiling must still surface it.
    tracker_objs = _objs(tracked)

    # Each of the 4 tiles returns the same tiny phone in the top-left corner.
    # After remapping they sit at different full-frame positions; one tile
    # (the top-left) places the phone right on top of the wrist.
    tile_phone = (
        np.array([[55.0, 165.0, 65.0, 175.0]], dtype=np.float64),
        np.array([0.9], dtype=np.float64),
        ["phone"],
    )
    empty_tile = (
        np.zeros((0, 4), dtype=np.float64),
        np.zeros((0,), dtype=np.float64),
        [],
    )
    detector = FakeDetector(
        [pose], devices_per_tile=[tile_phone, empty_tile, empty_tile, empty_tile]
    )
    tracker = FakeTracker([tracker_objs])

    tiling_on = cfg.inference.tiling.model_copy(update={"enabled": True})
    inf = cfg.inference.model_copy(update={"tiling": tiling_on, "detect_every_n": 1})
    cfg_tiled = cfg.model_copy(update={"inference": inf})
    engine = RiskEngine(
        cfg_tiled.temporal, cfg_tiled.eviction, tau_prox=cfg_tiled.spatial.tau_presence
    )
    pipeline = Pipeline(detector=detector, tracker=tracker, risk_engine=engine, cfg=cfg_tiled)

    out = pipeline.step(frame, dt=0.0, now=0.0, frame_idx=0)
    # Tiled devices show up in the HUD device list even though the tracker had none.
    assert len(out.devices) == 1
    assert out.devices[0].kind == "phone"


def test_stale_tracks_evicted_after_window(cfg: AppConfig) -> None:
    bbox = (10.0, 10.0, 110.0, 210.0)
    wrist = (60.0, 190.0)
    tracked_present = [TrackedPerson(track_id=42, bbox=bbox, score=0.9)]
    pose_present = _pose_for([bbox], wrists=[wrist])

    # First frame: track present. Later frames: tracker returns no people.
    tracker = FakeTracker(
        [_objs(tracked_present)] + [_objs([])] * 3
    )
    detector = FakeDetector([pose_present] + [_empty_pose()] * 3)
    pipeline = _make_pipeline(cfg, detector, tracker)

    first = pipeline.step(_dummy_frame(), dt=0.0, now=0.0, frame_idx=0)
    assert any(s.track_id == 42 for s in first.statuses)

    # One tick just after seeing it (inside window) — still present.
    still = pipeline.step(_dummy_frame(), dt=1.0, now=1.0, frame_idx=1)
    assert any(s.track_id == 42 for s in still.statuses)

    # Jump well past stale_track_seconds; engine evicts after update() runs.
    beyond = cfg.eviction.stale_track_seconds + 5.0
    pipeline.step(_dummy_frame(), dt=beyond - 1.0, now=beyond, frame_idx=2)
    after = pipeline.step(_dummy_frame(), dt=0.0, now=beyond + 0.1, frame_idx=3)
    assert all(s.track_id != 42 for s in after.statuses)
