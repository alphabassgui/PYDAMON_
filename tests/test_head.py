"""Unit tests for :mod:`pydamon.analytics.head`."""

from __future__ import annotations

import numpy as np

from pydamon.analytics.contracts import L_EAR, L_EYE, NOSE, R_EAR, R_EYE
from pydamon.analytics.head import looking_away_magnitude

COCO_K = 17
TAU_KP = 0.35
TAU_YAW = 0.35


def _kp(
    *,
    nose: tuple[float, float, float] = (0.0, 0.0, 0.0),
    l_eye: tuple[float, float, float] = (0.0, 0.0, 0.0),
    r_eye: tuple[float, float, float] = (0.0, 0.0, 0.0),
    l_ear: tuple[float, float, float] = (0.0, 0.0, 0.0),
    r_ear: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    k = np.zeros((COCO_K, 3), dtype=np.float64)
    k[NOSE] = nose
    k[L_EYE] = l_eye
    k[R_EYE] = r_eye
    k[L_EAR] = l_ear
    k[R_EAR] = r_ear
    return k


# Face coordinate convention here: the left ear is at x=120, the right ear at
# x=80, so the midpoint is x=100 and the half-width is 20. Nose at x=100 is
# forward, moving away from 100 is a head turn.


def test_forward_face_with_ears_returns_zero() -> None:
    k = _kp(
        nose=(100.0, 100.0, 0.9),
        l_ear=(120.0, 100.0, 0.9),
        r_ear=(80.0, 100.0, 0.9),
    )
    assert looking_away_magnitude(k, tau_kp=TAU_KP, tau_yaw=TAU_YAW) == 0.0


def test_slight_turn_below_tau_yaw_returns_zero() -> None:
    # offset = 6/20 = 0.30 < tau_yaw=0.35.
    k = _kp(
        nose=(106.0, 100.0, 0.9),
        l_ear=(120.0, 100.0, 0.9),
        r_ear=(80.0, 100.0, 0.9),
    )
    assert looking_away_magnitude(k, tau_kp=TAU_KP, tau_yaw=TAU_YAW) == 0.0


def test_strong_turn_right_returns_high_magnitude() -> None:
    # offset = 18/20 = 0.9; h = (0.9 - 0.35) / 0.65 ≈ 0.846.
    k = _kp(
        nose=(82.0, 100.0, 0.9),
        l_ear=(120.0, 100.0, 0.9),
        r_ear=(80.0, 100.0, 0.9),
    )
    h = looking_away_magnitude(k, tau_kp=TAU_KP, tau_yaw=TAU_YAW)
    assert 0.5 < h < 1.0


def test_full_profile_clamps_to_one() -> None:
    # offset >> 1: nose way past the left ear.
    k = _kp(
        nose=(160.0, 100.0, 0.9),
        l_ear=(120.0, 100.0, 0.9),
        r_ear=(80.0, 100.0, 0.9),
    )
    assert looking_away_magnitude(k, tau_kp=TAU_KP, tau_yaw=TAU_YAW) == 1.0


def test_magnitude_is_symmetric_left_vs_right_turn() -> None:
    right = _kp(
        nose=(85.0, 100.0, 0.9),
        l_ear=(120.0, 100.0, 0.9),
        r_ear=(80.0, 100.0, 0.9),
    )
    left = _kp(
        nose=(115.0, 100.0, 0.9),
        l_ear=(120.0, 100.0, 0.9),
        r_ear=(80.0, 100.0, 0.9),
    )
    hr = looking_away_magnitude(right, tau_kp=TAU_KP, tau_yaw=TAU_YAW)
    hl = looking_away_magnitude(left, tau_kp=TAU_KP, tau_yaw=TAU_YAW)
    assert hr == hl > 0.0


def test_missing_nose_confidence_returns_zero() -> None:
    k = _kp(
        nose=(82.0, 100.0, 0.1),  # below tau_kp
        l_ear=(120.0, 100.0, 0.9),
        r_ear=(80.0, 100.0, 0.9),
    )
    assert looking_away_magnitude(k, tau_kp=TAU_KP, tau_yaw=TAU_YAW) == 0.0


def test_missing_both_pairs_returns_zero() -> None:
    k = _kp(nose=(82.0, 100.0, 0.9))  # eyes and ears all zero conf
    assert looking_away_magnitude(k, tau_kp=TAU_KP, tau_yaw=TAU_YAW) == 0.0


def test_falls_back_to_eyes_when_ears_missing() -> None:
    # Eyes separated by 20 (same geometry as ears earlier). Strong turn.
    k = _kp(
        nose=(82.0, 100.0, 0.9),
        l_eye=(120.0, 100.0, 0.9),
        r_eye=(80.0, 100.0, 0.9),
    )
    h = looking_away_magnitude(k, tau_kp=TAU_KP, tau_yaw=TAU_YAW)
    assert h > 0.5


def test_ears_preferred_over_eyes_when_both_present() -> None:
    # Give the ears a geometry that says "forward" and the eyes one that
    # says "strongly turned" — the result must follow the ears (zero).
    k = _kp(
        nose=(100.0, 100.0, 0.9),
        l_eye=(60.0, 100.0, 0.9),
        r_eye=(140.0, 100.0, 0.9),  # eyes would say forward anyway
        l_ear=(120.0, 100.0, 0.9),
        r_ear=(80.0, 100.0, 0.9),
    )
    # Swap: ears forward, eyes "turned" strongly off-center.
    k2 = _kp(
        nose=(140.0, 100.0, 0.9),
        l_eye=(100.0, 100.0, 0.9),
        r_eye=(60.0, 100.0, 0.9),
        l_ear=(160.0, 100.0, 0.9),  # ears midpoint = 120, nose at 140 → off 20/40 = 0.5
        r_ear=(80.0, 100.0, 0.9),
    )
    assert looking_away_magnitude(k, tau_kp=TAU_KP, tau_yaw=TAU_YAW) == 0.0
    # k2: offset = 0.5, h = (0.5 - 0.35)/0.65 ≈ 0.23
    h2 = looking_away_magnitude(k2, tau_kp=TAU_KP, tau_yaw=TAU_YAW)
    assert 0.0 < h2 < 0.5


def test_coincident_pair_returns_zero() -> None:
    k = _kp(
        nose=(82.0, 100.0, 0.9),
        l_ear=(100.0, 100.0, 0.9),
        r_ear=(100.0, 100.0, 0.9),  # half_w == 0
    )
    assert looking_away_magnitude(k, tau_kp=TAU_KP, tau_yaw=TAU_YAW) == 0.0


def test_monotonic_in_offset() -> None:
    def h_at(nose_x: float) -> float:
        k = _kp(
            nose=(nose_x, 100.0, 0.9),
            l_ear=(120.0, 100.0, 0.9),
            r_ear=(80.0, 100.0, 0.9),
        )
        return looking_away_magnitude(k, tau_kp=TAU_KP, tau_yaw=TAU_YAW)

    xs = [100.0, 108.0, 112.0, 116.0, 120.0]
    hs = [h_at(x) for x in xs]
    for a, b in zip(hs[:-1], hs[1:], strict=True):
        assert b >= a
