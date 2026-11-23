"""Spatial assignment tests — pure logic, no vision stack."""

from __future__ import annotations

import math

import pytest

from pydamon.analytics.spatial import (
    assign_devices,
    assign_phones,
    d_norm,
    point_to_bbox_distance,
    torso_scale,
)
from tests.conftest import make_keypoints, make_phone, make_student

HIGH_KP = 0.9
LOW_KP = 0.1


# ----------------------------------------------------------------- torso_scale


def test_torso_scale_uses_shoulder_width_when_larger() -> None:
    kp = make_keypoints(
        l_shoulder=(100.0, 100.0, HIGH_KP),
        r_shoulder=(300.0, 100.0, HIGH_KP),  # shoulder width 200
    )
    bbox = (0.0, 0.0, 400.0, 200.0)  # bbox_height 200 → ratio*h = 110
    s = torso_scale(kp, bbox, tau_kp=0.35, torso_scale_bbox_ratio=0.55)
    assert s == 200.0


def test_torso_scale_falls_back_to_bbox_ratio_when_low_conf() -> None:
    kp = make_keypoints(
        l_shoulder=(100.0, 100.0, LOW_KP),  # ineligible
        r_shoulder=(300.0, 100.0, HIGH_KP),
    )
    bbox = (0.0, 0.0, 400.0, 200.0)  # fallback = 0.55 * 200 = 110
    s = torso_scale(kp, bbox, tau_kp=0.35, torso_scale_bbox_ratio=0.55)
    assert s == pytest.approx(110.0)


def test_torso_scale_falls_back_when_shoulders_too_close() -> None:
    kp = make_keypoints(
        l_shoulder=(195.0, 100.0, HIGH_KP),
        r_shoulder=(205.0, 100.0, HIGH_KP),  # width = 10
    )
    bbox = (0.0, 0.0, 400.0, 200.0)  # fallback 110 > shoulder width 10
    s = torso_scale(kp, bbox, tau_kp=0.35, torso_scale_bbox_ratio=0.55)
    assert s == pytest.approx(110.0)


# ---------------------------------------------------------------------- d_norm


def test_d_norm_scales_by_torso() -> None:
    assert math.isclose(d_norm((0.0, 0.0), (100.0, 0.0), 200.0), 0.5)


def test_d_norm_returns_inf_on_nonpositive_scale() -> None:
    assert math.isinf(d_norm((0.0, 0.0), (10.0, 0.0), 0.0))


# -------------------------------------------- scale-fairness: front vs back row


def test_back_row_student_has_higher_d_norm_for_equal_pixel_distance() -> None:
    # Same physical distance (50 px) to the phone, but different torso scales.
    front = make_student(
        track_id=1,
        bbox=(0.0, 0.0, 400.0, 400.0),
        keypoints=make_keypoints(
            l_shoulder=(100.0, 200.0, HIGH_KP),
            r_shoulder=(300.0, 200.0, HIGH_KP),  # width 200
            l_wrist=(200.0, 260.0, HIGH_KP),
        ),
    )
    back = make_student(
        track_id=2,
        bbox=(600.0, 0.0, 700.0, 100.0),
        keypoints=make_keypoints(
            l_shoulder=(620.0, 50.0, HIGH_KP),
            r_shoulder=(680.0, 50.0, HIGH_KP),  # width 60 > 0.55*100=55
            l_wrist=(650.0, 60.0, HIGH_KP),
        ),
    )
    phone_front = make_phone(center=(250.0, 260.0))  # 50 px from front wrist
    phone_back = make_phone(center=(700.0, 60.0))  # 50 px from back wrist

    result = assign_phones(
        [front, back],
        [phone_front, phone_back],
        tau_kp=0.35,
        tau_prox=0.85,
        torso_scale_bbox_ratio=0.55,
    )
    by_phone = {a.phone_idx: a for a in result.assignments}
    assert by_phone[0].track_id == 1
    assert by_phone[1].track_id == 2
    # Back-row normalized distance must be strictly larger.
    assert by_phone[1].d_norm > by_phone[0].d_norm


# ------------------------------------------------- nearest-wrist tie-break


def test_phone_goes_to_smaller_d_norm_when_two_wrists_compete() -> None:
    near = make_student(
        track_id=1,
        bbox=(0.0, 0.0, 200.0, 200.0),
        keypoints=make_keypoints(
            l_shoulder=(60.0, 100.0, HIGH_KP),
            r_shoulder=(140.0, 100.0, HIGH_KP),  # width 80 (fallback 110 wins)
            l_wrist=(100.0, 120.0, HIGH_KP),  # 20 px below phone
        ),
    )
    far = make_student(
        track_id=2,
        bbox=(300.0, 0.0, 500.0, 200.0),
        keypoints=make_keypoints(
            l_shoulder=(360.0, 100.0, HIGH_KP),
            r_shoulder=(440.0, 100.0, HIGH_KP),
            l_wrist=(100.0, 150.0, HIGH_KP),  # 50 px below phone
        ),
    )
    phone = make_phone(center=(100.0, 100.0))
    result = assign_phones(
        [near, far],
        [phone],
        tau_kp=0.35,
        tau_prox=0.85,
        torso_scale_bbox_ratio=0.55,
    )
    assert len(result.assignments) == 1
    assert result.assignments[0].track_id == 1


# ------------------------------------------------- tau_prox rejection


def test_phone_beyond_tau_prox_is_unassigned() -> None:
    student = make_student(
        track_id=1,
        bbox=(0.0, 0.0, 200.0, 200.0),
        keypoints=make_keypoints(
            l_shoulder=(60.0, 100.0, HIGH_KP),
            r_shoulder=(140.0, 100.0, HIGH_KP),
            l_wrist=(100.0, 100.0, HIGH_KP),
        ),
    )
    # S = max(80, 110) = 110. Place phone at distance 110 → d_norm = 1.0 > 0.85.
    phone = make_phone(center=(210.0, 100.0))
    result = assign_phones(
        [student],
        [phone],
        tau_kp=0.35,
        tau_prox=0.85,
        torso_scale_bbox_ratio=0.55,
    )
    assert result.assignments == []
    assert result.unassigned == [0]


def test_low_confidence_wrist_is_ineligible_even_if_closest() -> None:
    # Low-conf wrist is right under the phone; a high-conf far wrist still wins
    # because the near one is filtered out before argmin.
    closer = make_student(
        track_id=1,
        bbox=(0.0, 0.0, 200.0, 200.0),
        keypoints=make_keypoints(
            l_shoulder=(60.0, 100.0, HIGH_KP),
            r_shoulder=(140.0, 100.0, HIGH_KP),
            l_wrist=(100.0, 100.0, LOW_KP),  # ineligible
        ),
    )
    farther = make_student(
        track_id=2,
        bbox=(300.0, 0.0, 500.0, 200.0),
        keypoints=make_keypoints(
            l_shoulder=(360.0, 100.0, HIGH_KP),
            r_shoulder=(440.0, 100.0, HIGH_KP),
            l_wrist=(120.0, 100.0, HIGH_KP),
        ),
    )
    phone = make_phone(center=(100.0, 100.0))
    result = assign_phones(
        [closer, farther],
        [phone],
        tau_kp=0.35,
        tau_prox=0.85,
        torso_scale_bbox_ratio=0.55,
    )
    assert len(result.assignments) == 1
    assert result.assignments[0].track_id == 2


# -------------------------------------- no bbox-overlap fallback


def test_phone_inside_student_bbox_without_eligible_wrist_is_unassigned() -> None:
    """Phone sits well inside the student's bbox but both wrists are low-conf.

    If a bbox-overlap fallback existed it would wrongly grab this phone.
    """
    student = make_student(
        track_id=1,
        bbox=(0.0, 0.0, 400.0, 400.0),
        keypoints=make_keypoints(
            l_shoulder=(100.0, 200.0, HIGH_KP),
            r_shoulder=(300.0, 200.0, HIGH_KP),
            l_wrist=(200.0, 210.0, LOW_KP),
            r_wrist=(200.0, 220.0, LOW_KP),
        ),
    )
    phone = make_phone(center=(200.0, 215.0))  # dead-center in bbox
    result = assign_phones(
        [student],
        [phone],
        tau_kp=0.35,
        tau_prox=0.85,
        torso_scale_bbox_ratio=0.55,
    )
    assert result.assignments == []
    assert result.unassigned == [0]


# ------------------------------------------------ presence-based assign_devices


def test_point_to_bbox_distance_zero_inside_and_positive_outside() -> None:
    bbox = (0.0, 0.0, 100.0, 100.0)
    assert point_to_bbox_distance((50.0, 50.0), bbox) == 0.0
    assert point_to_bbox_distance((130.0, 50.0), bbox) == pytest.approx(30.0)


def _student_with_scale(track_id: int, bbox: tuple[float, float, float, float]):
    # Shoulders 100px apart → torso_scale is a predictable 100.0 (> bbox ratio).
    x1, _, x2, _ = bbox
    cx = 0.5 * (x1 + x2)
    kp = make_keypoints(
        l_shoulder=(cx - 50.0, 100.0, HIGH_KP),
        r_shoulder=(cx + 50.0, 100.0, HIGH_KP),
    )
    return make_student(track_id=track_id, bbox=bbox, keypoints=kp)


def test_device_inside_bbox_is_associated() -> None:
    student = _student_with_scale(1, (0.0, 0.0, 200.0, 300.0))
    device = make_phone(center=(100.0, 150.0))  # inside the bbox
    out = assign_devices(
        [student], [device], tau_presence=1.0, tau_kp=0.35, torso_scale_bbox_ratio=0.55
    )
    assert len(out) == 1
    assert out[0].track_id == 1
    assert out[0].d_pres == pytest.approx(0.0)


def test_far_device_is_unassigned() -> None:
    student = _student_with_scale(1, (0.0, 0.0, 200.0, 300.0))
    device = make_phone(center=(1000.0, 1000.0))  # far away
    out = assign_devices(
        [student], [device], tau_presence=1.0, tau_kp=0.35, torso_scale_bbox_ratio=0.55
    )
    assert out == []


def test_device_attributed_to_nearest_student() -> None:
    a = _student_with_scale(1, (0.0, 0.0, 100.0, 300.0))
    b = _student_with_scale(2, (400.0, 0.0, 500.0, 300.0))
    device = make_phone(center=(130.0, 150.0))  # just right of A, far from B
    out = assign_devices(
        [a, b], [device], tau_presence=1.0, tau_kp=0.35, torso_scale_bbox_ratio=0.55
    )
    assert len(out) == 1
    assert out[0].track_id == 1
