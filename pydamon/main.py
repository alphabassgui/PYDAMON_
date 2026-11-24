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
from pydamon.ingestion.stream_reader import StreamReader, classify_source
from pydamon.pipeline import Pipeline, PipelineOutput
from pydamon.runtime import (
    build_startup_summary,
    check_port_free,
    describe_source_problem,
    format_banner,
)
from pydamon.server import OperatorState, WebServer
from pydamon.server import serve as serve_web
from pydamon.storage.clip_recorder import ClipRecorder
from pydamon.storage.database import EventDatabase
from pydamon.storage.evidence import EvidencePolicy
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


class _Window:
    """Owns the single cv2 display window and its keyboard controls.

    Created with ``WINDOW_NORMAL`` so the frame scales to fill the window
    (the old implicit auto-size window left the feed pinned small in a
    corner on maximise). ``f`` toggles true fullscreen; ``q`` quits.
    """

    def __init__(self, cfg: AppConfig) -> None:
        self._title = cfg.display.window_title
        self._quit_key = ord(cfg.display.quit_key)
        self._fullscreen_key = ord(cfg.display.fullscreen_key)
        self._fullscreen = bool(cfg.display.start_fullscreen)

    def create(self) -> None:
        cv2.namedWindow(self._title, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        self._apply_fullscreen()

    def _apply_fullscreen(self) -> None:
        prop = cv2.WINDOW_FULLSCREEN if self._fullscreen else cv2.WINDOW_NORMAL
        cv2.setWindowProperty(self._title, cv2.WND_PROP_FULLSCREEN, prop)

    def show(self, frame: np.ndarray) -> None:
        cv2.imshow(self._title, frame)

    def poll(self) -> bool:
        """Pump the event loop for one key. Return True if quit was requested."""
        key = cv2.waitKey(_WAITKEY_POLL_MS) & 0xFF
        if key == self._quit_key:
            return True
        if key == self._fullscreen_key:
            self._fullscreen = not self._fullscreen
            self._apply_fullscreen()
        return False

    def destroy(self) -> None:
        cv2.destroyAllWindows()


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    try:
        cfg = _apply_device_override(load_config(args.config), args.device)
    except FileNotFoundError:
        print(f"[pydamon] config file not found: {args.config}")
        return 1
    except Exception as exc:  # malformed YAML or failed schema validation
        print(f"[pydamon] invalid config ({args.config}): {exc}")
        return 1
    source = _parse_source(args.source)

    print(format_banner(build_startup_summary(cfg, source, web_enabled=args.web)))

    # Fail fast on a taken web port instead of a uvicorn traceback mid-startup.
    if args.web and not check_port_free(cfg.server.host, cfg.server.port):
        print(
            f"[pydamon] web port {cfg.server.host}:{cfg.server.port} is already in "
            "use. Close the other process or change server.port in the config."
        )
        return 1

    reader = StreamReader(source, cfg)
    reader.start()

    # Surface a clear message when the source isn't live at startup. A file
    # that won't open is fatal; a live source keeps reconnecting, so warn.
    problem = describe_source_problem(classify_source(source), source, reader.status)
    if problem is not None:
        print(f"[pydamon] {problem}")
        if classify_source(source) == "file":
            reader.stop()
            return 1

    try:
        detector = YoloDetector(cfg)
    except Exception as exc:  # model/weights/ultralytics failure — exit cleanly
        print(
            f"[pydamon] failed to load detection models: {exc}\n"
            "          Check the weight files, your install, and (for first run) "
            "network access for the auto-download."
        )
        reader.stop()
        return 1
    try:
        detector.warmup()
    except Exception as exc:  # best-effort: a warmup failure must not block startup
        print(f"[pydamon] model warmup skipped: {exc}")
    tracker = PersonTracker(detector, cfg)
    risk_engine = RiskEngine(
        cfg.temporal,
        cfg.eviction,
        tau_prox=cfg.spatial.tau_presence,
        head_weight=cfg.head.head_weight,
    )
    # A HudRenderer is needed whenever we want an annotated frame — either for
    # the local cv2 window or for the web console's MJPEG stream.
    hud = HudRenderer(cfg.hud) if (args.show_hud or args.web) else None
    window = _Window(cfg) if args.show_hud else None
    if window is not None:
        window.create()
    operator_state: OperatorState | None = None
    web_server: WebServer | None = None
    if args.web:
        operator_state = OperatorState()
        web_server = serve_web(operator_state, risk_engine, cfg.server)
    pipeline = Pipeline(
        detector=detector,
        tracker=tracker,
        risk_engine=risk_engine,
        cfg=cfg,
    )

    # Evidence capture (non-blocking): SQLite event log + MP4 clip recorder.
    database: EventDatabase | None = None
    recorder: ClipRecorder | None = None
    policy: EvidencePolicy | None = None
    if cfg.evidence.enabled:
        database = EventDatabase(cfg.evidence.db_path, queue_max=cfg.evidence.queue_max)
        database.start()
        recorder = ClipRecorder(
            clips_dir=cfg.evidence.clips_dir,
            fps=cfg.evidence.clip_fps,
            pre_seconds=cfg.evidence.clip_pre_seconds,
            post_seconds=cfg.evidence.clip_post_seconds,
        )
        recorder.start()
        policy = EvidencePolicy(
            log_on=cfg.evidence.log_on,
            clip_on=cfg.evidence.clip_on,
            clip_cooldown_s=cfg.evidence.clip_cooldown_seconds,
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
                if window is not None:
                    window.show(_placeholder_frame(f"{status} :: {source}"))
                    if window.poll():
                        break
                else:
                    time.sleep(_SIGNAL_LOST_SLEEP_S)
                continue

            frame, ts = item
            dt = 0.0 if prev_t is None else max(0.0, ts - prev_t)
            prev_t = ts

            out = pipeline.step(frame, dt=dt, now=ts, frame_idx=frame_idx)
            frame_idx += 1

            display_frame = frame
            if hud is not None:
                fps_smoothed = _ema_fps(fps_smoothed, dt)
                telemetry = _build_telemetry(str(source), fps_smoothed, out)
                display_frame = hud.render(
                    frame,
                    statuses={s.track_id: s for s in out.statuses},
                    tracked=out.tracked,
                    phone_by_track=out.phone_by_track,
                    devices=out.devices,
                    telemetry=telemetry,
                )
                if window is not None:
                    window.show(display_frame)
                if operator_state is not None:
                    operator_state.publish(
                        frame=display_frame,
                        telemetry=telemetry,
                        statuses=tuple(out.statuses),
                        t=ts,
                    )

            # Evidence: buffer the (annotated) frame and persist state-entry
            # events, attaching a clip when a student enters CHEATING_RISK.
            if recorder is not None:
                recorder.add_frame(display_frame, ts)
            if policy is not None and database is not None:
                for rec in policy.update(out.statuses, ts):
                    if rec.needs_clip and recorder is not None:
                        rec.clip_path = recorder.trigger(rec.track_id, ts)
                    database.log(rec)

            if window is not None and window.poll():
                break
    except KeyboardInterrupt:
        # Ctrl+C is a normal operator exit — swallow the traceback.
        pass
    finally:
        reader.stop()
        if web_server is not None:
            web_server.stop()
        if recorder is not None:
            recorder.close()
        if database is not None:
            database.close()
        if window is not None:
            window.destroy()

    return 0


if __name__ == "__main__":
    sys.exit(cast(int, main()))
