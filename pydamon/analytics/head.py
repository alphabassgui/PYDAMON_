"""Pure head-pose estimator for the "looking around" suspicion signal.

Given the COCO-17 keypoints the pose model already emits, estimate a
normalized horizontal head-turn magnitude ``h in [0, 1]``. ``h`` is 0 for
a face pointing forward and rises toward 1 as the nose moves off the
midline between the ears (preferred) or eyes (fallback). The signal is
zero whenever the needed keypoints are below ``tau_kp``.

Zero OpenCV / IO imports. Fully unit-tested in ``tests/test_head.py``.
"""

from __future__ import annotations

import numpy as np

from pydamon.analytics.contracts import L_EAR, L_EYE, NOSE, R_EAR, R_EYE


def looking_away_magnitude(
    keypoints: np.ndarray,
    *,
    tau_kp: float,
    tau_yaw: float,
) -> float:
    """Return ``h in [0, 1]`` — the looking-away magnitude for one student.

    The estimate is the horizontal offset of the nose from the midpoint of
    the two side-face keypoints, normalized by half their separation:
    ``offset = |nose_x - mx| / (w / 2)``. A forward-facing head has
    ``offset ~ 0``; a strong profile pushes ``offset`` toward 1 and beyond.

    ``offset`` is then mapped through ``tau_yaw`` (the threshold at which
    we count the head as "looking away") so ``h`` is strictly 0 for
    ``offset <= tau_yaw`` and ramps linearly to 1 at ``offset >= 1.0``.

    The ear pair is preferred over the eye pair, because when the head
    turns sharply one ear typically remains visible while the far eye
    does not. If neither pair has both endpoints with confidence
    ``>= tau_kp`` — or the nose itself is below ``tau_kp`` — the function
    returns ``0.0``.
    """
    if keypoints.shape[0] <= max(L_EAR, R_EAR, L_EYE, R_EYE, NOSE):
        return 0.0

    nose = keypoints[NOSE]
    if float(nose[2]) < tau_kp:
        return 0.0

    pair = _select_face_pair(keypoints, tau_kp=tau_kp)
    if pair is None:
        return 0.0
    left_x, right_x = pair

    half_w = abs(left_x - right_x) * 0.5
    if half_w <= 0.0:
        return 0.0

    midpoint_x = 0.5 * (left_x + right_x)
    offset = abs(float(nose[0]) - midpoint_x) / half_w

    if offset <= tau_yaw:
        return 0.0
    span = 1.0 - tau_yaw
    if span <= 0.0:
        return 1.0 if offset > tau_yaw else 0.0
    h = (offset - tau_yaw) / span
    if h >= 1.0:
        return 1.0
    return h


def _select_face_pair(
    keypoints: np.ndarray, *, tau_kp: float
) -> tuple[float, float] | None:
    """Return (left_x, right_x) from ears if confident, else eyes, else None."""
    l_ear = keypoints[L_EAR]
    r_ear = keypoints[R_EAR]
    if float(l_ear[2]) >= tau_kp and float(r_ear[2]) >= tau_kp:
        return float(l_ear[0]), float(r_ear[0])
    l_eye = keypoints[L_EYE]
    r_eye = keypoints[R_EYE]
    if float(l_eye[2]) >= tau_kp and float(r_eye[2]) >= tau_kp:
        return float(l_eye[0]), float(r_eye[0])
    return None
