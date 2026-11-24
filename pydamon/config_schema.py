"""Pydantic schema for ``config/default.yaml``.

All runtime tunables for PYDAMON_ live in that YAML file; this module is the
single source of truth for its shape and validation. ``extra="forbid"`` is set
everywhere so a stray key fails loudly instead of being silently ignored.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field
from pydantic.functional_validators import AfterValidator


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


StateName = Literal["NORMAL", "REVIEW", "CHEATING_RISK"]


class DetectionCfg(_StrictModel):
    person_class_id: int = Field(ge=0)
    phone_class_id: int = Field(ge=0)
    laptop_class_id: int = Field(ge=0)


class KeypointsCfg(_StrictModel):
    tau_kp: float = Field(gt=0.0, le=1.0)


class HeadCfg(_StrictModel):
    # Nose offset from the ear/eye midline (fraction of half-span) at which
    # we start counting the head as "looking away".
    tau_yaw: float = Field(ge=0.0, lt=1.0)
    # Weight of the head signal when combined with the device signal:
    # ``I = max(I_device, head_weight * h)``.
    head_weight: float = Field(ge=0.0, le=1.0)


class SpatialCfg(_StrictModel):
    tau_prox: float = Field(gt=0.0)  # legacy wrist-proximity gate (assign_phones)
    tau_presence: float = Field(gt=0.0)  # device-near-student gate (assign_devices)
    torso_scale_bbox_ratio: float = Field(gt=0.0, le=1.0)


class TemporalCfg(_StrictModel):
    alpha_gain: float = Field(gt=0.0)
    beta_decay: float = Field(gt=0.0)
    beta_occ_decay: float = Field(gt=0.0)
    enter_review: float = Field(gt=0.0, lt=100.0)
    exit_review: float = Field(ge=0.0, lt=100.0)
    enter_cheating: float = Field(gt=0.0, le=100.0)
    exit_cheating: float = Field(gt=0.0, lt=100.0)


class TrackingCfg(_StrictModel):
    track_buffer: int = Field(gt=0)
    iou_match_thresh: float = Field(gt=0.0, le=1.0)


class ModelsCfg(_StrictModel):
    object_det: str
    pose: str
    object_det_cpu: str
    pose_cpu: str


class TilingCfg(_StrictModel):
    """Overlapping-tile device inference for small/distant phones + laptops.

    When ``enabled`` is true, the pipeline reruns the object model over
    ``rows*cols`` overlapping crops of the full-resolution frame and merges
    the device detections, replacing the single-pass device set. Person
    detection and ByteTrack are untouched.
    """

    enabled: bool
    rows: int = Field(ge=1, le=8)
    cols: int = Field(ge=1, le=8)
    overlap: float = Field(ge=0.0, lt=1.0)
    nms_iou: float = Field(gt=0.0, le=1.0)


class InferenceCfg(_StrictModel):
    device: Literal["auto", "cuda", "mps", "cpu"]
    half: bool
    imgsz: int = Field(gt=0)
    object_conf: float = Field(gt=0.0, le=1.0)
    pose_conf: float = Field(gt=0.0, le=1.0)
    detect_every_n: int = Field(ge=1)  # 1 = run models every frame; N = stride
    tiling: TilingCfg


class EvictionCfg(_StrictModel):
    stale_track_seconds: float = Field(gt=0.0)


class EvidenceCfg(_StrictModel):
    clip_on: list[StateName]
    log_on: list[StateName]
    enabled: bool
    db_path: str = Field(min_length=1)
    clips_dir: str = Field(min_length=1)
    clip_pre_seconds: float = Field(gt=0.0)
    clip_post_seconds: float = Field(ge=0.0)
    clip_fps: int = Field(gt=0)
    clip_cooldown_seconds: float = Field(ge=0.0)
    queue_max: int = Field(gt=0)


class IngestionCfg(_StrictModel):
    stale_timeout_s: float = Field(gt=0.0)
    reconnect_backoff_base_s: float = Field(gt=0.0)
    reconnect_backoff_max_s: float = Field(gt=0.0)
    reconnect_backoff_factor: float = Field(gt=1.0)
    capture_buffer_size: int = Field(ge=1)  # cv2 CAP_PROP_BUFFERSIZE; 1 = lowest latency


def _validate_bgr(value: list[int]) -> list[int]:
    if len(value) != 3:
        raise ValueError(f"BGR color must have exactly 3 channels, got {len(value)}")
    for ch in value:
        if not 0 <= ch <= 255:
            raise ValueError(f"BGR channel must be in [0, 255], got {ch}")
    return value


BgrColor = Annotated[list[int], AfterValidator(_validate_bgr)]


class HudColorsCfg(_StrictModel):
    normal: BgrColor
    review: BgrColor
    cheating: BgrColor
    text: BgrColor
    panel: BgrColor


class HudCfg(_StrictModel):
    colors: HudColorsCfg
    panel_opacity: float = Field(ge=0.0, le=1.0)
    line_thickness: int = Field(gt=0)
    font_scale: float = Field(gt=0.0)
    corner_radius: int = Field(gt=0)
    draw_ellipse: bool
    ellipse_color: BgrColor
    ellipse_thickness: int = Field(gt=0)


class DisplayCfg(_StrictModel):
    window_title: str = Field(min_length=1)
    quit_key: str = Field(min_length=1, max_length=1)
    fullscreen_key: str = Field(min_length=1, max_length=1)
    start_fullscreen: bool
    show_fps: bool


class ServerCfg(_StrictModel):
    host: str = Field(min_length=1)
    port: int = Field(gt=0, le=65535)
    jpeg_quality: int = Field(ge=1, le=100)
    stream_fps: float = Field(gt=0.0)
    ws_interval_s: float = Field(gt=0.0)


class AppConfig(_StrictModel):
    detection: DetectionCfg
    keypoints: KeypointsCfg
    head: HeadCfg
    spatial: SpatialCfg
    temporal: TemporalCfg
    tracking: TrackingCfg
    eviction: EvictionCfg
    evidence: EvidenceCfg
    models: ModelsCfg
    inference: InferenceCfg
    ingestion: IngestionCfg
    hud: HudCfg
    display: DisplayCfg
    server: ServerCfg


def load_config(path: str | Path) -> AppConfig:
    """Load and validate the PYDAMON_ config YAML at ``path``."""
    text = Path(path).read_text(encoding="utf-8")
    raw = yaml.safe_load(text)
    if not isinstance(raw, dict):
        raise ValueError(f"Config root must be a mapping, got {type(raw).__name__}")
    return AppConfig.model_validate(raw)


def _validate_batch(value: int) -> int:
    # Ultralytics convention: -1 = auto-batch, otherwise a positive batch size.
    if value == 0:
        raise ValueError("batch must be -1 (auto) or a positive integer, not 0")
    return value


Batch = Annotated[int, Field(ge=-1), AfterValidator(_validate_batch)]


class TrainingConfig(_StrictModel):
    """Schema for ``config/finetune.yaml`` — the YOLO fine-tuning workflow.

    Fine-tuning is a separate program from the live monitor (see
    ``scripts/train.py`` and :mod:`pydamon.training`), so its tunables live in
    their own file with their own root model rather than inside
    :class:`AppConfig`. Same ``extra="forbid"`` discipline applies.
    """

    base_weights: str = Field(min_length=1)  # checkpoint to fine-tune from
    data: str = Field(min_length=1)  # path to the ultralytics dataset data.yaml
    epochs: int = Field(gt=0)
    imgsz: int = Field(gt=0)
    batch: Batch  # -1 = auto, else positive
    device: Literal["auto", "cuda", "mps", "cpu"]
    patience: int = Field(ge=0)  # early-stop patience in epochs; 0 disables
    project: str = Field(min_length=1)  # output root, e.g. runs/finetune
    name: str = Field(min_length=1)  # run name -> <project>/<name>/
    seed: int = Field(ge=0)


def load_training_config(path: str | Path) -> TrainingConfig:
    """Load and validate the PYDAMON_ fine-tuning config YAML at ``path``."""
    text = Path(path).read_text(encoding="utf-8")
    raw = yaml.safe_load(text)
    if not isinstance(raw, dict):
        raise ValueError(f"Config root must be a mapping, got {type(raw).__name__}")
    return TrainingConfig.model_validate(raw)
