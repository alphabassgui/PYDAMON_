"""Unit tests for the pure CLI startup/runtime helpers (Final-polish slice).

All headless: no camera, no model, no display. Covers the startup banner,
the calibration YAML export, the web-port pre-flight, the source-problem
describer, and the CPU-fallback weight/device selection.
"""

from __future__ import annotations

import socket

import yaml

from pydamon.config_schema import AppConfig
from pydamon.runtime import (
    build_startup_summary,
    calibration_snippet_yaml,
    check_port_free,
    describe_source_problem,
    format_banner,
)
from pydamon.vision.detector import resolved_device, resolved_weights


def _with_device(cfg: AppConfig, device: str) -> AppConfig:
    new_inf = cfg.inference.model_copy(update={"device": device})
    return cfg.model_copy(update={"inference": new_inf})


# ------------------------------------------------------------- startup banner


def test_summary_reports_cpu_weights_when_device_cpu(cfg: AppConfig) -> None:
    summary = build_startup_summary(_with_device(cfg, "cpu"), 0, web_enabled=True)
    assert summary.resolved_device == "cpu"
    # CPU fallback: the *_cpu (nano) weights must be the ones selected.
    assert summary.object_weights == cfg.models.object_det_cpu
    assert summary.pose_weights == cfg.models.pose_cpu
    assert summary.web_url == f"http://{cfg.server.host}:{cfg.server.port}/"


def test_summary_uses_gpu_weights_when_device_cuda(cfg: AppConfig) -> None:
    summary = build_startup_summary(_with_device(cfg, "cuda"), 0, web_enabled=False)
    assert summary.object_weights == cfg.models.object_det
    assert summary.pose_weights == cfg.models.pose
    assert summary.web_url is None


def test_banner_contains_key_resolved_fields(cfg: AppConfig) -> None:
    summary = build_startup_summary(_with_device(cfg, "cpu"), "0", web_enabled=True)
    banner = format_banner(summary)
    assert "PYDAMON_" in banner
    assert cfg.models.object_det_cpu in banner
    assert str(cfg.inference.imgsz) in banner
    assert "http://" in banner
    assert "off" in banner  # tiling is off by default


def test_banner_notes_requested_when_auto_resolves_elsewhere(cfg: AppConfig) -> None:
    summary = build_startup_summary(cfg, 0, web_enabled=False)  # device: auto
    banner = format_banner(summary)
    if summary.requested_device != summary.resolved_device:
        assert "requested:" in banner


def test_banner_shows_web_off_when_disabled(cfg: AppConfig) -> None:
    summary = build_startup_summary(cfg, 0, web_enabled=False)
    assert "off" in format_banner(summary)


# ------------------------------------------------------------- calibration export


def test_calibration_snippet_is_valid_yaml_with_expected_keys() -> None:
    text = calibration_snippet_yaml(alpha_gain=42.5, beta_decay=9.0, tau_presence=1.75)
    parsed = yaml.safe_load(text)
    assert parsed["temporal"]["alpha_gain"] == 42.5
    assert parsed["temporal"]["beta_decay"] == 9.0
    assert parsed["spatial"]["tau_presence"] == 1.75


def test_calibration_snippet_has_paste_header() -> None:
    text = calibration_snippet_yaml(1.0, 2.0, 3.0)
    assert text.lstrip().startswith("#")
    assert "default.yaml" in text


# --------------------------------------------------------------- port pre-flight


def test_check_port_free_detects_free_and_used_port() -> None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))  # ephemeral free port
    port = sock.getsockname()[1]
    sock.listen(1)
    try:
        assert check_port_free("127.0.0.1", port) is False
    finally:
        sock.close()
    # Once released, the same port is reported free.
    assert check_port_free("127.0.0.1", port) is True


# ------------------------------------------------------------ source problems


def test_describe_source_problem_none_when_live() -> None:
    assert describe_source_problem("webcam", 0, "LIVE") is None


def test_describe_source_problem_file_mentions_file() -> None:
    msg = describe_source_problem("file", "clip.mp4", "SIGNAL_LOST")
    assert msg is not None and "file" in msg.lower()


def test_describe_source_problem_webcam_mentions_webcam() -> None:
    msg = describe_source_problem("webcam", 0, "SIGNAL_LOST")
    assert msg is not None and "webcam" in msg.lower()


def test_describe_source_problem_rtsp_mentions_retry() -> None:
    msg = describe_source_problem("rtsp", "rtsp://cam/stream", "RECONNECTING")
    assert msg is not None and "retry" in msg.lower()


# ------------------------------------------------- CPU-fallback selection (direct)


def test_resolved_device_is_identity_for_explicit_backends(cfg: AppConfig) -> None:
    assert resolved_device(_with_device(cfg, "cpu")) == "cpu"


def test_resolved_device_auto_returns_a_valid_backend(cfg: AppConfig) -> None:
    assert resolved_device(_with_device(cfg, "auto")) in {"cuda", "mps", "cpu"}


def test_resolved_weights_swaps_to_cpu_nano(cfg: AppConfig) -> None:
    assert resolved_weights(cfg, "cpu") == (cfg.models.object_det_cpu, cfg.models.pose_cpu)
    assert resolved_weights(cfg, "cuda") == (cfg.models.object_det, cfg.models.pose)
