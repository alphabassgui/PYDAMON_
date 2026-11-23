"""Tactical HUD renderer.

Draws the state-colored overlay described in DESIGN.md onto numpy frames using
only OpenCV. No windowing, no inference. The engine's internal state enum
(``NORMAL`` / ``REVIEW`` / ``CHEATING_RISK`` — with underscore) is kept separate
from the HUD display label (``CHEATING RISK`` — with a space) by
:data:`STATE_DISPLAY_LABEL`. The two must never be confused.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from pydamon.analytics.contracts import (
    L_HIP,
    L_SHOULDER,
    L_WRIST,
    R_HIP,
    R_SHOULDER,
    R_WRIST,
    DetectedPhone,
    Reason,
    State,
    StudentRiskStatus,
    TrackedStudent,
)
from pydamon.config_schema import HudCfg

# ---------------------------------------------------------------- display map

# Space vs underscore is load-bearing: engine state never carries a space,
# HUD text never carries an underscore.
STATE_DISPLAY_LABEL: Mapping[State, str] = {
    "NORMAL": "NORMAL",
    "REVIEW": "REVIEW",
    "CHEATING_RISK": "CHEATING RISK",
}

# Device kind → HUD label.
DEVICE_DISPLAY_LABEL: Mapping[str, str] = {
    "phone": "CELL PHONE",
    "laptop": "LAPTOP",
}

# Reason → HUD label. Underscore→space for the same reason as the state map.
REASON_DISPLAY_LABEL: Mapping[Reason, str] = {
    "NONE": "",
    "DEVICE": "DEVICE",
    "LOOKING_AROUND": "LOOKING AROUND",
}

# Style constants that are not user-tunable (pure visual geometry).
_WRIST_CORE_RADIUS = 5
_WRIST_GLOW_RADIUS = 8
_WRIST_GLOW_THICKNESS = 1
_CALLOUT_PAD_X = 10
_CALLOUT_PAD_Y = 8
_CALLOUT_LINE_GAP = 6
_CALLOUT_BOX_GAP = 6  # gap between the callout panel and the student box
_STATUS_BAR_HEIGHT = 28
_DASH_LEN_PX = 10
_DASH_GAP_PX = 6
_FONT_LINE_THICKNESS = 1

# Upper-body ellipse geometry, expressed as fractions of the student bbox.
# Centred on the upper third so it wraps head + shoulders, like the reference.
_ELLIPSE_CENTRE_Y_FRAC = 0.32
_ELLIPSE_HALF_W_FRAC = 0.55
_ELLIPSE_HALF_H_FRAC = 0.30


@dataclass(slots=True, frozen=True)
class HudTelemetry:
    """Snapshot of pipeline health for the status bar."""

    source: str
    fps: float
    tracked_count: int
    normal_count: int
    review_count: int
    cheating_count: int


# ------------------------------------------------------------------- helpers


def _bgr(seq: list[int]) -> tuple[int, int, int]:
    return (int(seq[0]), int(seq[1]), int(seq[2]))


def _clamp_point(x: float, y: float, w: int, h: int) -> tuple[int, int]:
    xi = 0 if x < 0 else (w - 1 if x > w - 1 else int(x))
    yi = 0 if y < 0 else (h - 1 if y > h - 1 else int(y))
    return xi, yi


def _draw_rounded_rect(
    frame: np.ndarray,
    p1: tuple[int, int],
    p2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int,
    radius: int,
) -> None:
    """Draw a rounded rectangle: four straight edges plus four quarter arcs."""
    x1, y1 = p1
    x2, y2 = p2
    r = max(1, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))
    # Straight edges (inset by the corner radius).
    cv2.line(frame, (x1 + r, y1), (x2 - r, y1), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x1 + r, y2), (x2 - r, y2), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x1, y1 + r), (x1, y2 - r), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x2, y1 + r), (x2, y2 - r), color, thickness, cv2.LINE_AA)
    # Corner arcs: (centre, axes, rotation, start, end).
    corners = (
        ((x1 + r, y1 + r), 180),
        ((x2 - r, y1 + r), 270),
        ((x2 - r, y2 - r), 0),
        ((x1 + r, y2 - r), 90),
    )
    for centre, angle in corners:
        cv2.ellipse(
            frame, centre, (r, r), angle, 0, 90, color, thickness, cv2.LINE_AA
        )


def _draw_dashed_line(
    frame: np.ndarray,
    p0: tuple[int, int],
    p1: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int,
) -> None:
    x0, y0 = p0
    x1, y1 = p1
    dx = x1 - x0
    dy = y1 - y0
    length = float(np.hypot(dx, dy))
    if length < 1.0:
        return
    step = _DASH_LEN_PX + _DASH_GAP_PX
    ux = dx / length
    uy = dy / length
    traveled = 0.0
    while traveled < length:
        seg_end = min(traveled + _DASH_LEN_PX, length)
        sx = int(x0 + ux * traveled)
        sy = int(y0 + uy * traveled)
        ex = int(x0 + ux * seg_end)
        ey = int(y0 + uy * seg_end)
        cv2.line(frame, (sx, sy), (ex, ey), color, thickness, lineType=cv2.LINE_AA)
        traveled += step


# ------------------------------------------------------------------- renderer


class HudRenderer:
    """Precomputes style, draws HUD primitives into caller-owned frames."""

    def __init__(self, cfg: HudCfg, *, font: int = cv2.FONT_HERSHEY_SIMPLEX) -> None:
        self._font = font
        self._thickness = int(cfg.line_thickness)
        self._font_scale = float(cfg.font_scale)
        self._corner_radius = int(cfg.corner_radius)
        self._draw_ellipse = bool(cfg.draw_ellipse)
        self._ellipse_color = _bgr(cfg.ellipse_color)
        self._ellipse_thickness = int(cfg.ellipse_thickness)
        self._panel_opacity = float(cfg.panel_opacity)

        self._state_color: dict[State, tuple[int, int, int]] = {
            "NORMAL": _bgr(cfg.colors.normal),
            "REVIEW": _bgr(cfg.colors.review),
            "CHEATING_RISK": _bgr(cfg.colors.cheating),
        }
        self._text_color: tuple[int, int, int] = _bgr(cfg.colors.text)
        self._panel_color: tuple[int, int, int] = _bgr(cfg.colors.panel)
        self._cheating_color: tuple[int, int, int] = self._state_color["CHEATING_RISK"]
        # Detected devices are drawn immediately (before attribution) in amber.
        self._device_color: tuple[int, int, int] = self._state_color["REVIEW"]

    # ------------------------------------------------------------- lookups

    def state_color(self, state: State) -> tuple[int, int, int]:
        return self._state_color[state]

    def state_label(self, state: State) -> str:
        return STATE_DISPLAY_LABEL[state]

    # --------------------------------------------------------------- draw

    def draw_student(
        self,
        frame: np.ndarray,
        status: StudentRiskStatus,
        tracked: TrackedStudent,
    ) -> np.ndarray:
        h, w = frame.shape[:2]
        color = self._state_color[status.state]
        x1f, y1f, x2f, y2f = tracked.bbox
        x1, y1 = _clamp_point(x1f, y1f, w, h)
        x2, y2 = _clamp_point(x2f, y2f, w, h)
        if x2 <= x1 or y2 <= y1:
            return frame
        t = self._thickness

        # Rounded bounding box, coloured by state.
        _draw_rounded_rect(frame, (x1, y1), (x2, y2), color, t, self._corner_radius)

        # Upper-body ellipse wrapping head + shoulders (constant accent colour,
        # so the box keeps sole ownership of the state colour).
        if self._draw_ellipse:
            cx = (x1 + x2) // 2
            cy = y1 + int((y2 - y1) * _ELLIPSE_CENTRE_Y_FRAC)
            ax = max(1, int((x2 - x1) * _ELLIPSE_HALF_W_FRAC))
            ay = max(1, int((y2 - y1) * _ELLIPSE_HALF_H_FRAC))
            cv2.ellipse(
                frame,
                (cx, cy),
                (ax, ay),
                0,
                0,
                360,
                self._ellipse_color,
                self._ellipse_thickness,
                cv2.LINE_AA,
            )

        # Wrist nodes + forearm bones. Prefer elbow->wrist (true forearm);
        # fall back to shoulder->wrist when the elbow keypoint is missing.
        kp = tracked.keypoints
        sides = (
            (L_WRIST, L_SHOULDER, tracked.left_elbow),
            (R_WRIST, R_SHOULDER, tracked.right_elbow),
        )
        for wrist_idx, shoulder_idx, elbow in sides:
            wx, wy, wc = float(kp[wrist_idx, 0]), float(kp[wrist_idx, 1]), float(kp[wrist_idx, 2])
            if wc <= 0.0:
                continue
            wp = _clamp_point(wx, wy, w, h)
            cv2.circle(frame, wp, _WRIST_CORE_RADIUS, color, -1, cv2.LINE_AA)
            cv2.circle(frame, wp, _WRIST_GLOW_RADIUS, color, _WRIST_GLOW_THICKNESS, cv2.LINE_AA)
            if elbow is not None:
                ep = _clamp_point(elbow[0], elbow[1], w, h)
                cv2.line(frame, ep, wp, color, t, cv2.LINE_AA)
                continue
            sc = float(kp[shoulder_idx, 2])
            if sc > 0.0:
                sp = _clamp_point(float(kp[shoulder_idx, 0]), float(kp[shoulder_idx, 1]), w, h)
                cv2.line(frame, sp, wp, color, t, cv2.LINE_AA)
        return frame

    def draw_device_box(self, frame: np.ndarray, device: DetectedPhone) -> np.ndarray:
        """Draw a box + label around a detected device, before any attribution.

        Gives immediate visual feedback that a phone/laptop was seen, even when
        it is not yet attributed to a student.
        """
        h, w = frame.shape[:2]
        x1f, y1f, x2f, y2f = device.bbox
        x1, y1 = _clamp_point(x1f, y1f, w, h)
        x2, y2 = _clamp_point(x2f, y2f, w, h)
        if x2 <= x1 or y2 <= y1:
            return frame
        cv2.rectangle(frame, (x1, y1), (x2, y2), self._device_color, 1, cv2.LINE_AA)
        label = f"{DEVICE_DISPLAY_LABEL.get(device.kind, device.kind.upper())} {device.conf:.2f}"
        ly = y1 - 4 if y1 - 4 > _STATUS_BAR_HEIGHT else y2 + 14
        cv2.putText(
            frame,
            label,
            (x1, ly),
            self._font,
            self._font_scale,
            self._device_color,
            _FONT_LINE_THICKNESS,
            cv2.LINE_AA,
        )
        return frame

    def draw_phone_vector(
        self,
        frame: np.ndarray,
        phone: DetectedPhone | None,
        tracked: TrackedStudent,
    ) -> np.ndarray:
        if phone is None:
            return frame
        h, w = frame.shape[:2]
        kp = tracked.keypoints
        lwc = float(kp[L_WRIST, 2])
        rwc = float(kp[R_WRIST, 2])
        # Anchor at the most-confident wrist if one is visible; otherwise fall
        # back to the student's bbox centre, so the link always draws under the
        # presence-based association (which does not require a wrist).
        if lwc <= 0.0 and rwc <= 0.0:
            bx1, by1, bx2, by2 = tracked.bbox
            wrist_xy = (0.5 * (bx1 + bx2), 0.5 * (by1 + by2))
        elif lwc >= rwc:
            wrist_xy = (float(kp[L_WRIST, 0]), float(kp[L_WRIST, 1]))
        else:
            wrist_xy = (float(kp[R_WRIST, 0]), float(kp[R_WRIST, 1]))
        wp = _clamp_point(*wrist_xy, w, h)
        pp = _clamp_point(phone.center[0], phone.center[1], w, h)
        _draw_dashed_line(frame, wp, pp, self._cheating_color, self._thickness)

        # Normalize distance by torso proxy (shoulder-hip span) if available,
        # else fall back to bbox diagonal so the label is always finite.
        torso = _torso_scale(tracked)
        dist = float(np.hypot(pp[0] - wp[0], pp[1] - wp[1]))
        d_norm = dist / torso if torso > 0.0 else 0.0
        label = f"DIST: {d_norm:.2f}"
        mx = (wp[0] + pp[0]) // 2
        my = (wp[1] + pp[1]) // 2
        cv2.putText(
            frame,
            label,
            (mx, my),
            self._font,
            self._font_scale,
            self._text_color,
            _FONT_LINE_THICKNESS,
            cv2.LINE_AA,
        )
        return frame

    def draw_callout(
        self,
        frame: np.ndarray,
        status: StudentRiskStatus,
        tracked: TrackedStudent,
        *,
        device: DetectedPhone | None = None,
    ) -> np.ndarray:
        state_color = self._state_color[status.state]
        label = STATE_DISPLAY_LABEL[status.state]
        lines: list[tuple[str, tuple[int, int, int]]] = [
            (label, state_color),
            (f"ID: {status.track_id} | RISK: {status.risk:.0f}%", self._text_color),
        ]
        if device is not None:
            dev_label = DEVICE_DISPLAY_LABEL.get(device.kind, device.kind.upper())
            lines.append((f"DEVICE: {dev_label} ({device.conf:.2f})", self._text_color))
        reason_label = REASON_DISPLAY_LABEL.get(status.reason, "")
        if reason_label:
            lines.append((f"REASON: {reason_label}", state_color))

        sizes = [
            cv2.getTextSize(text, self._font, self._font_scale, _FONT_LINE_THICKNESS)[0]
            for text, _ in lines
        ]
        text_w = max(sz[0] for sz in sizes)
        line_h = max(sz[1] for sz in sizes)
        panel_w = text_w + 2 * _CALLOUT_PAD_X
        panel_h = (
            2 * _CALLOUT_PAD_Y
            + len(lines) * line_h
            + (len(lines) - 1) * _CALLOUT_LINE_GAP
        )
        # Anchor to the student's own box: sit just above its top edge, or drop
        # just inside the top when there is no room above (near the status bar).
        fh, fw = frame.shape[:2]
        bx1, by1, _, _ = tracked.bbox
        x0 = int(bx1)
        x0 = max(0, min(x0, fw - 1 - panel_w))
        y0 = int(by1) - _CALLOUT_BOX_GAP - panel_h
        if y0 < _STATUS_BAR_HEIGHT:
            y0 = int(by1) + _CALLOUT_BOX_GAP
        y0 = max(_STATUS_BAR_HEIGHT, min(y0, fh - 1 - panel_h))
        x1 = min(fw - 1, x0 + panel_w)
        y1 = min(fh - 1, y0 + panel_h)

        overlay = frame.copy()
        cv2.rectangle(overlay, (x0, y0), (x1, y1), self._panel_color, -1)
        cv2.addWeighted(overlay, self._panel_opacity, frame, 1.0 - self._panel_opacity, 0.0, frame)
        cv2.rectangle(frame, (x0, y0), (x1, y1), state_color, _FONT_LINE_THICKNESS, cv2.LINE_AA)

        tx = x0 + _CALLOUT_PAD_X
        ty = y0 + _CALLOUT_PAD_Y + line_h
        for (text, color), _sz in zip(lines, sizes, strict=True):
            cv2.putText(
                frame,
                text,
                (tx, ty),
                self._font,
                self._font_scale,
                color,
                _FONT_LINE_THICKNESS,
                cv2.LINE_AA,
            )
            ty += line_h + _CALLOUT_LINE_GAP
        return frame

    def draw_status_bar(self, frame: np.ndarray, telemetry: HudTelemetry) -> np.ndarray:
        h, w = frame.shape[:2]
        bar_h = min(_STATUS_BAR_HEIGHT, h)
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, bar_h), self._panel_color, -1)
        cv2.addWeighted(overlay, self._panel_opacity, frame, 1.0 - self._panel_opacity, 0.0, frame)
        text = (
            f"SRC: {telemetry.source} | FPS: {telemetry.fps:4.1f} | "
            f"TRK: {telemetry.tracked_count} | "
            f"N: {telemetry.normal_count} | "
            f"R: {telemetry.review_count} | "
            f"C: {telemetry.cheating_count}"
        )
        (_, line_h), _ = cv2.getTextSize(
            text, self._font, self._font_scale, _FONT_LINE_THICKNESS
        )
        ty = (bar_h + line_h) // 2
        cv2.putText(
            frame,
            text,
            (_CALLOUT_PAD_X, ty),
            self._font,
            self._font_scale,
            self._text_color,
            _FONT_LINE_THICKNESS,
            cv2.LINE_AA,
        )
        return frame

    def render(
        self,
        frame: np.ndarray,
        *,
        statuses: Mapping[int, StudentRiskStatus],
        tracked: Mapping[int, TrackedStudent],
        phone_by_track: Mapping[int, DetectedPhone],
        telemetry: HudTelemetry,
        devices: Sequence[DetectedPhone] = (),
    ) -> np.ndarray:
        # Every detected device gets a box immediately, attributed or not.
        for device in devices:
            self.draw_device_box(frame, device)
        for tid, status in statuses.items():
            ts = tracked.get(tid)
            if ts is None:
                continue
            self.draw_student(frame, status, ts)
            phone = phone_by_track.get(tid)
            if phone is not None:
                self.draw_phone_vector(frame, phone, ts)
            self.draw_callout(frame, status, ts, device=phone)
        self.draw_status_bar(frame, telemetry)
        return frame


def _torso_scale(tracked: TrackedStudent) -> float:
    kp = tracked.keypoints
    pairs = ((L_SHOULDER, L_HIP), (R_SHOULDER, R_HIP))
    spans: list[float] = []
    for s_idx, h_idx in pairs:
        if float(kp[s_idx, 2]) > 0.0 and float(kp[h_idx, 2]) > 0.0:
            spans.append(
                float(np.hypot(kp[s_idx, 0] - kp[h_idx, 0], kp[s_idx, 1] - kp[h_idx, 1]))
            )
    if spans:
        return float(np.mean(spans))
    x1, y1, x2, y2 = tracked.bbox
    return float(np.hypot(x2 - x1, y2 - y1))
