"""Pure startup/runtime helpers for the CLI (``python -m pydamon.main``).

Everything here is headless and side-effect-light so it can be unit-tested
without a camera, a model, or a display server:

* the resolved-config **startup banner** (build + format are split so the
  formatting is testable from a plain dataclass),
* a paste-ready **calibration YAML snippet** for copying live-tuned values
  back into ``config/default.yaml``,
* a **port availability** check so ``--web`` fails with a clear message
  instead of a uvicorn traceback when the port is taken,
* a **source-problem** describer that turns a reader status into an operator
  -friendly line when a camera/stream/file won't open.

The CLI (:mod:`pydamon.main`) owns all the actual I/O and simply calls into
these; see ``pydamon/main.py``.
"""

from __future__ import annotations

import socket
from dataclasses import dataclass

from pydamon.config_schema import AppConfig
from pydamon.ingestion.stream_reader import SourceKind, Status
from pydamon.vision.detector import resolved_device, resolved_weights

_BANNER_WIDTH = 56
_SOCKET_BIND_TIMEOUT_S = 1.0


@dataclass(slots=True, frozen=True)
class StartupSummary:
    """Resolved runtime facts worth showing the operator before the loop."""

    source: str
    source_kind: SourceKind
    requested_device: str
    resolved_device: str
    object_weights: str
    pose_weights: str
    imgsz: int
    detect_every_n: int
    tiling_enabled: bool
    web_enabled: bool
    web_url: str | None
    evidence_enabled: bool
    db_path: str
    clips_dir: str


def build_startup_summary(
    cfg: AppConfig, source: int | str, *, web_enabled: bool
) -> StartupSummary:
    """Collect the resolved config facts for the startup banner.

    Device and weights are resolved exactly as :class:`YoloDetector` would,
    so the banner shows what the run will truly use — including the ``*_cpu``
    weight swap when the backend resolves to CPU.
    """
    device = resolved_device(cfg)
    obj_w, pose_w = resolved_weights(cfg, device)
    web_url = f"http://{cfg.server.host}:{cfg.server.port}/" if web_enabled else None
    return StartupSummary(
        source=str(source),
        source_kind=_classify_for_summary(source),
        requested_device=cfg.inference.device,
        resolved_device=device,
        object_weights=obj_w,
        pose_weights=pose_w,
        imgsz=cfg.inference.imgsz,
        detect_every_n=cfg.inference.detect_every_n,
        tiling_enabled=cfg.inference.tiling.enabled,
        web_enabled=web_enabled,
        web_url=web_url,
        evidence_enabled=cfg.evidence.enabled,
        db_path=cfg.evidence.db_path,
        clips_dir=cfg.evidence.clips_dir,
    )


def _classify_for_summary(source: int | str) -> SourceKind:
    # Deferred import keeps this module free of the ingestion classify path's
    # own imports at module load; classify_source is pure.
    from pydamon.ingestion.stream_reader import classify_source

    return classify_source(source)


def format_banner(summary: StartupSummary) -> str:
    """Render a :class:`StartupSummary` as a fixed-width text banner."""
    device_line = summary.resolved_device
    if summary.requested_device != summary.resolved_device:
        device_line = f"{summary.resolved_device}  (requested: {summary.requested_device})"

    tiling = "on" if summary.tiling_enabled else "off"
    web = summary.web_url if summary.web_enabled and summary.web_url else "off"
    if summary.evidence_enabled:
        evidence = f"on  → {summary.db_path}, {summary.clips_dir}"
    else:
        evidence = "off"

    rows = [
        ("source", f"{summary.source}  ({summary.source_kind})"),
        ("device", device_line),
        ("object", summary.object_weights),
        ("pose", summary.pose_weights),
        ("imgsz", str(summary.imgsz)),
        ("tiling", tiling),
        ("detect", f"every {summary.detect_every_n} frame(s)"),
        ("web", web),
        ("evidence", evidence),
    ]

    bar = "=" * _BANNER_WIDTH
    sep = "-" * _BANNER_WIDTH
    lines = [bar, " PYDAMON_  ·  real-time exam monitor", sep]
    lines.extend(f" {label:<9}: {value}" for label, value in rows)
    lines.append(bar)
    return "\n".join(lines)


def calibration_snippet_yaml(
    alpha_gain: float, beta_decay: float, tau_presence: float
) -> str:
    """Return a paste-ready YAML snippet of the live calibration scalars.

    Live slider changes are deliberately not written back to disk, so this
    gives the operator the exact ``temporal`` / ``spatial`` keys to copy into
    ``config/default.yaml`` to make a tuned setting permanent.
    """
    return (
        "# PYDAMON_ calibration — paste into config/default.yaml\n"
        "temporal:\n"
        f"  alpha_gain: {alpha_gain:.4g}\n"
        f"  beta_decay: {beta_decay:.4g}\n"
        "spatial:\n"
        f"  tau_presence: {tau_presence:.4g}\n"
    )


def check_port_free(host: str, port: int) -> bool:
    """True iff a TCP server can bind ``(host, port)`` right now.

    Used as a pre-flight for ``--web`` so an already-used port produces a
    clear message instead of an uvicorn traceback from the server thread.
    ``0.0.0.0`` is checked as-is (all interfaces), matching how uvicorn binds.
    """
    bind_host = "" if host == "0.0.0.0" else host
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(_SOCKET_BIND_TIMEOUT_S)
    try:
        sock.bind((bind_host, port))
    except OSError:
        return False
    finally:
        sock.close()
    return True


def describe_source_problem(
    kind: SourceKind, source: int | str, status: Status
) -> str | None:
    """Operator-friendly explanation when a source isn't live at startup.

    Returns ``None`` when the source opened fine (status ``LIVE``). For a
    file that won't open the caller should treat this as fatal; for a live
    source the reader keeps retrying, so the message is a warning.
    """
    if status == "LIVE":
        return None
    if kind == "file":
        return (
            f"Could not open video file '{source}'. Check the path exists and "
            "the format/codec is supported by your OpenCV build."
        )
    if kind == "webcam":
        return (
            f"Could not open webcam index {source}. Check it's connected and "
            "not already in use by another application."
        )
    # rtsp / network stream: the reader will keep reconnecting.
    return (
        f"Could not connect to stream '{source}' yet — will keep retrying. "
        "Check the URL, the network, and that the camera is streaming."
    )
