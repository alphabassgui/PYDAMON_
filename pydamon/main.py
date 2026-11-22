"""CLI entry point: ``python -m pydamon.main``.

Owns the real-time loop (I/O, cv2 window, FPS smoothing) and nothing else —
all analytics work lives in :class:`pydamon.pipeline.Pipeline`. Do not test
this module via pytest; it is the only file in the project that touches a
display server.
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import cast

import cv2
import numpy as np

from pydamon.analytics.temporal import RiskEngine
from pydamon.config_schema import AppConfig, load_config
from pydamon.ingestion.stream_reader import StreamReader
from pydamon.pipeline import Pipeline, PipelineOutput
from pydamon.ui.hud_renderer import HudRenderer, HudTelemetry
from pydamon.vision.detector import YoloDetector
from pydamon.vision.tracker import PersonTracker

_FPS_EMA_ALPHA = 0.1
_WAITKEY_POLL_MS = 1
_SIGNAL_LOST_SLEEP_S = 0.05
_PLACEHOLDER_W = 960
_PLACEHOLDER_H = 540


def _parse_source(s: str) -> int | str:
    if s.isdigit():
        return int(s)
    if s.startswith("-") and s[1:].isdigit():
        return int(s)
    return s


def _apply_device_override(cfg: AppConfig, device: str | None) -> AppConfig:
    if device is None:
        return cfg
    new_inf = cfg.inference.model_copy(update={"device": device})
    return cfg.model_copy(update={"inference": new_inf})


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="pydamon.main", description="PYDAMON_ live runner")
    p.add_argument("--source", default="0")
    p.add_argument("--config", default="config/default.yaml")
    p.add_argument("--show-hud", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--device", choices=["auto", "cuda", "cpu", "mps"], default=None)
    p.add_argument("--web", action="store_true", default=False)
    return p


def _ema_fps(prev: float, dt: float) -> float:
    if dt <= 0.0:
        return prev
    inst = 1.0 / dt
    if prev <= 0.0:
        return inst
    return (1.0 - _FPS_EMA_ALPHA) * prev + _FPS_EMA_ALPHA * inst


def _count(statuses: list, state_name: str) -> int:
    return sum(1 for s in statuses if s.state == state_name)


def _build_telemetry(
    source: str, fps: float, out: PipelineOutput
) -> HudTelemetry:
    return HudTelemetry(
        source=source,
        fps=fps,
        tracked_count=len(out.tracked),
        normal_count=_count(out.statuses, "NORMAL"),
        review_count=_count(out.statuses, "REVIEW"),
        cheating_count=_count(out.statuses, "CHEATING_RISK"),
    )


def _placeholder_frame(label: str) -> np.ndarray:
    canvas = np.zeros((_PLACEHOLDER_H, _PLACEHOLDER_W, 3), dtype=np.uint8)
    cv2.putText(
        canvas,
        label,
        (24, _PLACEHOLDER_H // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (249, 245, 241),
        2,
        cv2.LINE_AA,
    )
    return canvas


def _waitkey_quit(cfg: AppConfig) -> bool:
    return (cv2.waitKey(_WAITKEY_POLL_MS) & 0xFF) == ord(cfg.display.quit_key)


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    cfg = _apply_device_override(load_config(args.config), args.device)
    source = _parse_source(args.source)

    if args.web:
        print(
            "[pydamon] --web: the web console arrives in a later slice; "
            "continuing with the local HUD."
        )

    reader = StreamReader(source, cfg)
    reader.start()

    detector = YoloDetector(cfg)
    tracker = PersonTracker(detector, cfg)
    risk_engine = RiskEngine(
        cfg.temporal, cfg.eviction, tau_prox=cfg.spatial.tau_prox
    )
    hud = HudRenderer(cfg.hud) if args.show_hud else None
    pipeline = Pipeline(
        detector=detector,
        tracker=tracker,
        risk_engine=risk_engine,
        cfg=cfg,
    )

    prev_t: float | None = None
    fps_smoothed = 0.0
    frame_idx = 0

    try:
        while True:
            item = reader.read()
            if item is None:
                status = reader.status
                if status == "ENDED":
                    break
                if hud is not None:
                    canvas = _placeholder_frame(f"{status} :: {source}")
                    cv2.imshow(cfg.display.window_title, canvas)
                    if _waitkey_quit(cfg):
                        break
                else:
                    time.sleep(_SIGNAL_LOST_SLEEP_S)
                continue

            frame, ts = item
            dt = 0.0 if prev_t is None else max(0.0, ts - prev_t)
            prev_t = ts

            out = pipeline.step(frame, dt=dt, now=ts, frame_idx=frame_idx)
            frame_idx += 1

            if hud is not None:
                fps_smoothed = _ema_fps(fps_smoothed, dt)
                telemetry = _build_telemetry(str(source), fps_smoothed, out)
                canvas = hud.render(
                    frame,
                    statuses={s.track_id: s for s in out.statuses},
                    tracked=out.tracked,
                    phone_by_track=out.phone_by_track,
                    telemetry=telemetry,
                )
                cv2.imshow(cfg.display.window_title, canvas)
                if _waitkey_quit(cfg):
                    break
    finally:
        reader.stop()
        if hud is not None:
            cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    sys.exit(cast(int, main()))
