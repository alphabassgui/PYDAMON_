"""Standalone perf probe: is the bottleneck the camera or the GPU?

Run:
    python scripts/diagnose_perf.py --source 0

It measures three things separately so you can see where the FPS goes:
  1. Raw camera capture FPS (no inference at all).
  2. Object+track inference time per frame (ms).
  3. Pose inference time per frame (ms).

A low capture FPS with fast inference means the webcam is the limit (common in
a dark room, where exposure time climbs). Fast capture with slow inference means
the models are the limit. Not part of the live app; not imported anywhere.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Allow running as a plain script from the repo root
# (python scripts/diagnose_perf.py): put the repo root on sys.path so the
# `pydamon` package resolves, just like `python -m` would.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402

from pydamon.config_schema import load_config  # noqa: E402
from pydamon.vision.detector import YoloDetector  # noqa: E402
from pydamon.vision.tracker import PersonTracker  # noqa: E402

_CAPTURE_SECONDS = 3.0
_INFER_FRAMES = 30


def _measure_capture_fps(cap: cv2.VideoCapture) -> tuple[float, int]:
    frames = 0
    start = time.perf_counter()
    while time.perf_counter() - start < _CAPTURE_SECONDS:
        ok, _frame = cap.read()
        if not ok:
            break
        frames += 1
    elapsed = time.perf_counter() - start
    fps = frames / elapsed if elapsed > 0 else 0.0
    return fps, frames


def _measure_inference(
    cap: cv2.VideoCapture, detector: YoloDetector, tracker: PersonTracker
) -> tuple[float, float]:
    track_ms: list[float] = []
    pose_ms: list[float] = []
    for _ in range(_INFER_FRAMES):
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        tracker.track(frame)
        t1 = time.perf_counter()
        detector.detect_pose(frame)
        t2 = time.perf_counter()
        track_ms.append((t1 - t0) * 1000.0)
        pose_ms.append((t2 - t1) * 1000.0)
    avg_track = sum(track_ms) / len(track_ms) if track_ms else 0.0
    avg_pose = sum(pose_ms) / len(pose_ms) if pose_ms else 0.0
    return avg_track, avg_pose


def main() -> int:
    parser = argparse.ArgumentParser(prog="diagnose_perf")
    parser.add_argument("--source", default="0")
    parser.add_argument("--config", default="config/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    source: int | str = int(args.source) if args.source.isdigit() else args.source

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[diagnose] could not open source {source!r}")
        return 1

    print("[diagnose] measuring raw camera capture FPS (no inference)...")
    cap_fps, n = _measure_capture_fps(cap)
    print(f"[diagnose] camera: {cap_fps:.1f} FPS over {n} frames")

    print("[diagnose] loading models + warmup...")
    detector = YoloDetector(cfg)
    detector.warmup()
    tracker = PersonTracker(detector, cfg)
    print(f"[diagnose] device: {detector.device}")

    print(f"[diagnose] timing inference over up to {_INFER_FRAMES} frames...")
    avg_track, avg_pose = _measure_inference(cap, detector, tracker)
    per_frame = avg_track + avg_pose
    infer_fps = 1000.0 / per_frame if per_frame > 0 else 0.0
    print(f"[diagnose] object+track: {avg_track:.1f} ms/frame")
    print(f"[diagnose] pose:         {avg_pose:.1f} ms/frame")
    print(f"[diagnose] inference ceiling: {infer_fps:.1f} FPS ({per_frame:.1f} ms/frame)")
    print(
        "[diagnose] verdict: "
        + (
            "camera-bound (lighting/exposure) — inference has headroom"
            if cap_fps > 0 and cap_fps < infer_fps
            else "inference-bound — the models are the limit"
        )
    )

    cap.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
