"""Headless tests for the HUD renderer.

Renders into in-memory numpy frames and asserts on the pixel buffer. No
``cv2.imshow`` or window creation.
"""

from __future__ import annotations

import numpy as np
import pytest

from pydamon.analytics.contracts import (
    L_HIP,
    R_HIP,
    R_SHOULDER,
    DetectedPhone,
    StudentRiskStatus,
)
from pydamon.config_schema import AppConfig
from pydamon.ui.hud_renderer import (
    STATE_DISPLAY_LABEL,
    HudRenderer,
    HudTelemetry,
)
from tests.conftest import make_keypoints, make_phone, make_student

FRAME_H = 480
FRAME_W = 640

# DESIGN.md hex tokens — tests re-derive BGR to catch a reversed-channel bug.
HEX_TOKENS = {
    "normal": "#10B981",
    "review": "#F59E0B",
    "cheating": "#EF4444",
    "text": "#F1F5F9",
    "panel": "#0B1118",
}


def _hex_to_bgr(hex_str: str) -> tuple[int, int, int]:
    h = hex_str.lstrip("#")
    r = int(h[0:2], 16)
    g = int(h[2:4], 16)
    b = int(h[4:6], 16)
    return (b, g, r)


@pytest.fixture
def frame() -> np.ndarray:
    return np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)


@pytest.fixture
def renderer(cfg: AppConfig) -> HudRenderer:
    return HudRenderer(cfg.hud)


@pytest.fixture
def telemetry() -> HudTelemetry:
    return HudTelemetry(
        source="test",
        fps=30.0,
        tracked_count=1,
        normal_count=1,
        review_count=0,
        cheating_count=0,
    )


def _status(track_id: int, state: str, risk: float) -> StudentRiskStatus:
    return StudentRiskStatus(
        track_id=track_id,
        risk=risk,
        state=state,  # type: ignore[arg-type]
        last_seen_t=0.0,
    )


# ------------------------------------------------------------- color + label


def test_state_color_matches_hex_reversed(cfg: AppConfig, renderer: HudRenderer) -> None:
    assert renderer.state_color("NORMAL") == _hex_to_bgr(HEX_TOKENS["normal"])
    assert renderer.state_color("REVIEW") == _hex_to_bgr(HEX_TOKENS["review"])
    assert renderer.state_color("CHEATING_RISK") == _hex_to_bgr(HEX_TOKENS["cheating"])
    # Also check the stored config matches the derivation.
    assert tuple(cfg.hud.colors.normal) == _hex_to_bgr(HEX_TOKENS["normal"])
    assert tuple(cfg.hud.colors.text) == _hex_to_bgr(HEX_TOKENS["text"])
    assert tuple(cfg.hud.colors.panel) == _hex_to_bgr(HEX_TOKENS["panel"])


def test_state_label_display_strings(renderer: HudRenderer) -> None:
    assert renderer.state_label("NORMAL") == "NORMAL"
    assert renderer.state_label("REVIEW") == "REVIEW"
    # The underscore-vs-space distinction is load-bearing.
    assert renderer.state_label("CHEATING_RISK") == "CHEATING RISK"
    assert "CHEATING RISK" != "CHEATING_RISK"
    assert STATE_DISPLAY_LABEL["CHEATING_RISK"] != "CHEATING_RISK"


# -------------------------------------------------------------- draw_student


def test_draw_student_mutates_and_preserves_shape(
    renderer: HudRenderer, frame: np.ndarray
) -> None:
    before = frame.copy()
    kp = make_keypoints(
        l_shoulder=(100.0, 200.0, 0.9),
        r_shoulder=(180.0, 200.0, 0.9),
        l_wrist=(110.0, 280.0, 0.9),
        r_wrist=(170.0, 280.0, 0.9),
    )
    ts = make_student(track_id=1, bbox=(90.0, 150.0, 220.0, 320.0), keypoints=kp)
    out = renderer.draw_student(frame, _status(1, "NORMAL", 10.0), ts)
    assert out.shape == before.shape
    assert out.dtype == before.dtype
    assert out.sum() > 0


def test_forearm_uses_elbow_when_present(
    renderer: HudRenderer, frame: np.ndarray
) -> None:
    # Both shoulder and elbow present: bone must go elbow->wrist, not shoulder->wrist.
    kp = make_keypoints(
        l_shoulder=(100.0, 100.0, 0.9),
        l_wrist=(100.0, 300.0, 0.9),
    )
    ts = make_student(
        track_id=1,
        bbox=(60.0, 60.0, 220.0, 340.0),
        keypoints=kp,
    )
    ts.left_elbow = (200.0, 200.0, 0.9)
    renderer.draw_student(frame, _status(1, "NORMAL", 10.0), ts)
    color = np.array(renderer.state_color("NORMAL"), dtype=np.uint8)
    # Pixel on the elbow->wrist diagonal (midpoint ~ (150, 250)).
    assert np.all(frame[250, 150] == color) or np.all(frame[249, 150] == color) or \
        np.all(frame[250, 149] == color) or np.all(frame[250, 151] == color)
    # Along the shoulder->wrist vertical line at (100, 200) the forearm must NOT be drawn.
    assert not np.all(frame[200, 100] == color)


def test_forearm_falls_back_to_shoulder_when_no_elbow(
    renderer: HudRenderer, frame: np.ndarray
) -> None:
    kp = make_keypoints(
        l_shoulder=(100.0, 100.0, 0.9),
        l_wrist=(100.0, 300.0, 0.9),
    )
    ts = make_student(
        track_id=1,
        bbox=(60.0, 60.0, 220.0, 340.0),
        keypoints=kp,
    )
    assert ts.left_elbow is None
    renderer.draw_student(frame, _status(1, "NORMAL", 10.0), ts)
    color = np.array(renderer.state_color("NORMAL"), dtype=np.uint8)
    # Shoulder->wrist is the vertical line x=100 from y=100..300. Midpoint y=200.
    assert np.all(frame[200, 100] == color)


def test_draw_student_tolerates_zero_conf_keypoints(
    renderer: HudRenderer, frame: np.ndarray
) -> None:
    kp = make_keypoints()  # all zero-conf
    ts = make_student(track_id=1, bbox=(50.0, 60.0, 200.0, 300.0), keypoints=kp)
    out = renderer.draw_student(frame, _status(1, "NORMAL", 0.0), ts)
    assert out.sum() > 0  # the rounded box + ellipse still paint pixels


def test_draw_student_paints_rounded_box_border_in_state_color(
    renderer: HudRenderer, frame: np.ndarray
) -> None:
    kp = make_keypoints()  # no keypoints: only the box + ellipse are drawn
    bbox = (100.0, 120.0, 260.0, 340.0)
    ts = make_student(track_id=5, bbox=bbox, keypoints=kp)
    renderer.draw_student(frame, _status(5, "REVIEW", 40.0), ts)
    amber = np.array(renderer.state_color("REVIEW"), dtype=np.uint8)
    x1, y1, x2, y2 = (int(v) for v in bbox)
    # The top edge midpoint lies on the rounded-box border in the state color.
    mid_x = (x1 + x2) // 2
    assert np.any(np.all(frame[y1 - 1 : y1 + 2, mid_x] == amber, axis=-1))


def test_draw_student_paints_ellipse_when_enabled(
    cfg: AppConfig, frame: np.ndarray
) -> None:
    assert cfg.hud.draw_ellipse is True
    renderer = HudRenderer(cfg.hud)
    kp = make_keypoints()
    ts = make_student(track_id=9, bbox=(100.0, 120.0, 260.0, 340.0), keypoints=kp)
    renderer.draw_student(frame, _status(9, "NORMAL", 0.0), ts)
    ellipse = np.array(tuple(cfg.hud.ellipse_color), dtype=np.uint8)
    assert np.any(np.all(frame == ellipse, axis=-1))


def test_cheating_student_paints_crimson_in_bbox(
    renderer: HudRenderer, frame: np.ndarray
) -> None:
    kp = make_keypoints()
    bbox = (100.0, 120.0, 260.0, 340.0)
    ts = make_student(track_id=7, bbox=bbox, keypoints=kp)
    renderer.draw_student(frame, _status(7, "CHEATING_RISK", 90.0), ts)
    x1, y1, x2, y2 = (int(v) for v in bbox)
    region = frame[y1 : y2 + 1, x1 : x2 + 1]
    crimson = np.array(renderer.state_color("CHEATING_RISK"), dtype=np.uint8)
    assert np.any(np.all(region == crimson, axis=-1))


# ---------------------------------------------------------- draw_phone_vector


def test_draw_phone_vector_none_leaves_frame_unchanged(
    renderer: HudRenderer, frame: np.ndarray
) -> None:
    before = frame.copy()
    kp = make_keypoints(l_wrist=(100.0, 100.0, 0.9))
    ts = make_student(track_id=1, bbox=(50.0, 60.0, 200.0, 300.0), keypoints=kp)
    out = renderer.draw_phone_vector(frame, None, ts)
    assert np.array_equal(before, out)


def test_draw_phone_vector_with_phone_mutates(
    renderer: HudRenderer, frame: np.ndarray
) -> None:
    before = frame.copy()
    kp = make_keypoints(
        l_shoulder=(100.0, 100.0, 0.9),
        l_wrist=(120.0, 180.0, 0.9),
    )
    # Use hips-aware keypoints via direct index set to exercise torso normalization.
    kp[L_HIP] = (100.0, 240.0, 0.9)
    kp[R_HIP] = (180.0, 240.0, 0.9)
    kp[R_SHOULDER] = (180.0, 100.0, 0.9)
    ts = make_student(track_id=1, bbox=(50.0, 60.0, 220.0, 320.0), keypoints=kp)
    phone = make_phone(center=(300.0, 250.0), conf=0.88)
    out = renderer.draw_phone_vector(frame, phone, ts)
    assert not np.array_equal(before, out)
    assert out.shape == before.shape


# ------------------------------------------------------------- draw_callout


def test_draw_device_box_paints_in_device_color(
    cfg: AppConfig, frame: np.ndarray
) -> None:
    renderer = HudRenderer(cfg.hud)
    device = DetectedPhone(
        bbox=(200.0, 200.0, 240.0, 240.0),
        conf=0.9,
        center=(220.0, 220.0),
        frame_idx=0,
        t=0.0,
        kind="laptop",
    )
    renderer.draw_device_box(frame, device)
    amber = np.array(renderer.state_color("REVIEW"), dtype=np.uint8)
    assert np.any(np.all(frame == amber, axis=-1))


def test_draw_callout_mutates(renderer: HudRenderer, frame: np.ndarray) -> None:
    before_sum = int(frame.sum())
    ts = make_student(
        track_id=3, bbox=(80.0, 200.0, 240.0, 400.0), keypoints=make_keypoints()
    )
    device = make_phone(center=(160.0, 300.0), conf=0.77)
    renderer.draw_callout(frame, _status(3, "REVIEW", 48.0), ts, device=device)
    assert int(frame.sum()) > before_sum


def test_draw_callout_anchors_near_its_box(
    renderer: HudRenderer, frame: np.ndarray
) -> None:
    # Two boxes far apart must produce callouts in their own column, not a
    # single shared top-left panel.
    ts_left = make_student(
        track_id=1, bbox=(40.0, 220.0, 180.0, 400.0), keypoints=make_keypoints()
    )
    ts_right = make_student(
        track_id=2, bbox=(440.0, 220.0, 600.0, 400.0), keypoints=make_keypoints()
    )
    renderer.draw_callout(frame, _status(1, "NORMAL", 5.0), ts_left)
    renderer.draw_callout(frame, _status(2, "CHEATING_RISK", 90.0), ts_right)
    left_cols = frame[:, 0:220].sum()
    right_cols = frame[:, 420:FRAME_W].sum()
    assert left_cols > 0
    assert right_cols > 0


# ----------------------------------------------------------- draw_status_bar


def test_draw_status_bar_touches_top_rows(
    renderer: HudRenderer, frame: np.ndarray, telemetry: HudTelemetry
) -> None:
    out = renderer.draw_status_bar(frame, telemetry)
    assert out.shape == (FRAME_H, FRAME_W, 3)
    assert out[0:4, :, :].sum() > 0
    # Rows well below the bar should remain untouched.
    assert out[FRAME_H - 1, :, :].sum() == 0


# --------------------------------------------------------------- render e2e


def test_render_two_tracks_with_phone(
    renderer: HudRenderer, frame: np.ndarray, telemetry: HudTelemetry
) -> None:
    kp_a = make_keypoints(
        l_shoulder=(120.0, 160.0, 0.9),
        r_shoulder=(180.0, 160.0, 0.9),
        l_wrist=(130.0, 240.0, 0.9),
        r_wrist=(170.0, 240.0, 0.9),
    )
    kp_a[L_HIP] = (125.0, 220.0, 0.9)
    kp_a[R_HIP] = (175.0, 220.0, 0.9)
    kp_b = make_keypoints(
        l_shoulder=(400.0, 160.0, 0.9),
        r_shoulder=(460.0, 160.0, 0.9),
        l_wrist=(410.0, 240.0, 0.9),
        r_wrist=(450.0, 240.0, 0.9),
    )
    kp_b[L_HIP] = (405.0, 220.0, 0.9)
    kp_b[R_HIP] = (455.0, 220.0, 0.9)
    ts_a = make_student(track_id=1, bbox=(100.0, 140.0, 220.0, 320.0), keypoints=kp_a)
    ts_b = make_student(track_id=2, bbox=(380.0, 140.0, 500.0, 320.0), keypoints=kp_b)
    phone = make_phone(center=(520.0, 300.0), conf=0.91)

    statuses = {
        1: _status(1, "NORMAL", 5.0),
        2: _status(2, "CHEATING_RISK", 88.0),
    }
    tracked = {1: ts_a, 2: ts_b}
    phones = {2: phone}

    out = renderer.render(
        frame,
        statuses=statuses,
        tracked=tracked,
        phone_by_track=phones,
        telemetry=telemetry,
    )
    assert out.shape == (FRAME_H, FRAME_W, 3)
    # Left region (track 1) and right region (track 2) both painted.
    assert out[140:320, 100:220].sum() > 0
    assert out[140:320, 380:500].sum() > 0
    # Crimson appears somewhere near the cheating student's bbox.
    crimson = np.array(renderer.state_color("CHEATING_RISK"), dtype=np.uint8)
    region_b = out[140:321, 380:501]
    assert np.any(np.all(region_b == crimson, axis=-1))
