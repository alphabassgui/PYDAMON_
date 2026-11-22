"""Pure unit tests for the vision tracker helpers.

No model loading — synthetic NumPy inputs only. The detector smoke test
is gated behind ``ultralytics`` availability and on-disk CPU weights so
the default suite stays offline and fast.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from pydamon.analytics.contracts import L_ELBOW, R_ELBOW, DetectedPhone, TrackedStudent
from pydamon.analytics.spatial import torso_scale
from pydamon.config_schema import AppConfig
from pydamon.vision.detector import PoseDetections, weights_exist
from pydamon.vision.tracker import (
    TrackedPerson,
    align_poses_to_tracks,
    assemble_tracked_students,
    iou_xyxy,
)
from tests.conftest import make_keypoints

STRONG_CONF = 0.9  # safely >= tau_kp and >= pose_conf for cfg defaults
WEAK_CONF = 0.1  # safely < tau_kp and < pose_conf for cfg defaults


# ---------------------------------------------------------------- iou_xyxy


def test_iou_xyxy_full_overlap() -> None:
    assert iou_xyxy((0.0, 0.0, 10.0, 10.0), (0.0, 0.0, 10.0, 10.0)) == pytest.approx(1.0)


def test_iou_xyxy_disjoint() -> None:
    assert iou_xyxy((0.0, 0.0, 5.0, 5.0), (10.0, 10.0, 20.0, 20.0)) == 0.0


def test_iou_xyxy_containment() -> None:
    # Smaller 2x2 box fully inside the 10x10 box → iou = 4 / 100.
    assert iou_xyxy((0.0, 0.0, 10.0, 10.0), (1.0, 1.0, 3.0, 3.0)) == pytest.approx(0.04)


def test_iou_xyxy_zero_area() -> None:
    assert iou_xyxy((5.0, 5.0, 5.0, 5.0), (0.0, 0.0, 10.0, 10.0)) == 0.0


# ------------------------------------------------- align_poses_to_tracks


def test_align_poses_matches_best_track() -> None:
    persons = [(0.0, 0.0, 10.0, 10.0), (100.0, 100.0, 120.0, 120.0)]
    poses = [(101.0, 101.0, 119.0, 119.0), (1.0, 1.0, 9.0, 9.0)]
    out = align_poses_to_tracks(persons, poses, iou_thresh=0.3)
    assert out == [1, 0]


def test_align_poses_rejects_below_threshold() -> None:
    persons = [(0.0, 0.0, 10.0, 10.0)]
    poses = [(100.0, 100.0, 110.0, 110.0)]
    out = align_poses_to_tracks(persons, poses, iou_thresh=0.5)
    assert out == [None]


def test_align_poses_each_person_used_once() -> None:
    persons = [(0.0, 0.0, 10.0, 10.0)]
    poses = [(0.0, 0.0, 10.0, 10.0), (0.0, 0.0, 10.0, 10.0)]
    out = align_poses_to_tracks(persons, poses, iou_thresh=0.5)
    assert out == [0, None]


# ------------------------------------------- assemble_tracked_students


def _one_person_pose_frame() -> tuple[list[TrackedPerson], PoseDetections]:
    bbox = (0.0, 0.0, 100.0, 200.0)
    kps = make_keypoints(
        l_shoulder=(60.0, 40.0, STRONG_CONF),
        r_shoulder=(40.0, 40.0, STRONG_CONF),
        l_wrist=(70.0, 150.0, STRONG_CONF),
        r_wrist=(30.0, 150.0, WEAK_CONF),  # below pose_conf → None
    )
    tracked = [TrackedPerson(track_id=7, bbox=bbox, score=0.95)]
    pose = PoseDetections(
        boxes=np.array([bbox], dtype=np.float64),
        scores=np.array([0.9], dtype=np.float64),
        keypoints=kps[np.newaxis, :, :],
    )
    return tracked, pose


def test_assemble_weak_wrist_becomes_none(cfg: AppConfig) -> None:
    tracked, pose = _one_person_pose_frame()
    out = assemble_tracked_students(
        tracked_people=tracked,
        pose=pose,
        phone_boxes=[],
        phone_scores=[],
        frame_idx=0,
        t=0.0,
        cfg=cfg,
    )
    assert len(out.students) == 1
    assert out.left_wrists[0] is not None
    assert out.right_wrists[0] is None


def test_assemble_populates_elbows_from_kpts_7_8(cfg: AppConfig) -> None:
    tracked, pose = _one_person_pose_frame()
    # Index 7 = left_elbow (strong), index 8 = right_elbow (weak, below pose_conf).
    pose.keypoints[0, L_ELBOW] = (65.0, 95.0, STRONG_CONF)
    pose.keypoints[0, R_ELBOW] = (35.0, 95.0, WEAK_CONF)
    out = assemble_tracked_students(
        tracked_people=tracked,
        pose=pose,
        phone_boxes=[],
        phone_scores=[],
        frame_idx=0,
        t=0.0,
        cfg=cfg,
    )
    s = out.students[0]
    assert s.left_elbow is not None
    assert s.left_elbow[0] == pytest.approx(65.0)
    assert s.left_elbow[1] == pytest.approx(95.0)
    assert s.right_elbow is None


def test_assemble_torso_scale_matches_analytics(cfg: AppConfig) -> None:
    tracked, pose = _one_person_pose_frame()
    out = assemble_tracked_students(
        tracked_people=tracked,
        pose=pose,
        phone_boxes=[],
        phone_scores=[],
        frame_idx=0,
        t=0.0,
        cfg=cfg,
    )
    expected = torso_scale(
        pose.keypoints[0],
        tracked[0].bbox,
        tau_kp=cfg.keypoints.tau_kp,
        torso_scale_bbox_ratio=cfg.spatial.torso_scale_bbox_ratio,
    )
    assert out.torso_scales_px[0] == pytest.approx(expected)


def test_assemble_phones_become_detected_phone(cfg: AppConfig) -> None:
    tracked, pose = _one_person_pose_frame()
    out = assemble_tracked_students(
        tracked_people=tracked,
        pose=pose,
        phone_boxes=[(10.0, 20.0, 30.0, 60.0)],
        phone_scores=[0.77],
        frame_idx=5,
        t=1.25,
        cfg=cfg,
    )
    assert len(out.phones) == 1
    phone = out.phones[0]
    assert isinstance(phone, DetectedPhone)
    assert phone.center == pytest.approx((20.0, 40.0))
    assert phone.conf == pytest.approx(0.77)
    assert phone.frame_idx == 5
    assert phone.t == pytest.approx(1.25)


def test_assemble_unmatched_pose_dropped(cfg: AppConfig) -> None:
    bbox = (0.0, 0.0, 100.0, 200.0)
    far_pose_bbox = (500.0, 500.0, 600.0, 700.0)
    kps = make_keypoints()
    tracked = [TrackedPerson(track_id=3, bbox=bbox, score=0.9)]
    pose = PoseDetections(
        boxes=np.array([far_pose_bbox], dtype=np.float64),
        scores=np.array([0.9], dtype=np.float64),
        keypoints=kps[np.newaxis, :, :],
    )
    out = assemble_tracked_students(
        tracked_people=tracked,
        pose=pose,
        phone_boxes=[],
        phone_scores=[],
        frame_idx=0,
        t=0.0,
        cfg=cfg,
    )
    assert out.students == []


def test_assemble_student_matches_contract(cfg: AppConfig) -> None:
    tracked, pose = _one_person_pose_frame()
    out = assemble_tracked_students(
        tracked_people=tracked,
        pose=pose,
        phone_boxes=[],
        phone_scores=[],
        frame_idx=11,
        t=0.5,
        cfg=cfg,
    )
    s = out.students[0]
    assert isinstance(s, TrackedStudent)
    assert s.track_id == 7
    assert s.frame_idx == 11
    assert s.t == pytest.approx(0.5)


# -------------------------------------------------------- detector smoke

_ULTRALYTICS_AVAILABLE = importlib.util.find_spec("ultralytics") is not None


@pytest.mark.skipif(
    not _ULTRALYTICS_AVAILABLE,
    reason="ultralytics not installed — offline suite skips YOLO smoke test",
)
def test_detector_smoke(cfg: AppConfig) -> None:
    if not weights_exist(cfg):
        pytest.skip("CPU YOLO weights not on disk; skipping smoke test")
    from pydamon.vision.detector import YoloDetector

    det = YoloDetector(cfg)
    frame = np.zeros((cfg.inference.imgsz, cfg.inference.imgsz, 3), dtype=np.uint8)
    obj = det.detect_objects(frame)
    pose = det.detect_pose(frame)
    assert obj.person_boxes.shape[1] == 4
    assert obj.phone_boxes.shape[1] == 4
    assert pose.keypoints.ndim == 3
