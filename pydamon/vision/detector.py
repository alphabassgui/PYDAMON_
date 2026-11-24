"""Thin inference wrapper over Ultralytics YOLO (object + pose).

Loads two models — one object detector and one pose estimator — picking
CUDA → MPS → CPU automatically when ``inference.device`` is ``"auto"``.
On CPU the ``*_cpu`` (nano) weights are substituted to keep latency
reasonable; FP16 (``half=True``) is only applied on CUDA.

This module is the inference boundary. It does **not** build the analytics
contracts (``TrackedStudent``/``DetectedPhone``) and it does **not** run
the tracker — those live in :mod:`pydamon.vision.tracker` so that
assembly / matching stays pure and testable.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from pydamon.config_schema import AppConfig

# ``Any`` is intentional: we cannot type-depend on ultralytics (no stubs,
# optional third-party) without forcing it into the test runtime.
_CUDA = "cuda"
_MPS = "mps"
_CPU = "cpu"


@dataclass(slots=True, frozen=True)
class ObjectDetections:
    """Filtered object detections for one frame.

    Only the person and phone classes (per ``config.detection``) are kept.
    Arrays are parallel; length equals the number of surviving detections.
    """

    person_boxes: np.ndarray  # (Np, 4) xyxy
    person_scores: np.ndarray  # (Np,)
    phone_boxes: np.ndarray  # (Nph, 4) xyxy
    phone_scores: np.ndarray  # (Nph,)


@dataclass(slots=True, frozen=True)
class PoseDetections:
    """Pose estimation output for one frame."""

    boxes: np.ndarray  # (N, 4) xyxy — person bbox that owns the skeleton
    scores: np.ndarray  # (N,)
    keypoints: np.ndarray  # (N, 17, 3): columns are x, y, conf


def _resolve_device(requested: str) -> str:
    """Resolve ``"auto"`` to the best available backend; otherwise identity."""
    if requested != "auto":
        return requested
    try:
        import torch  # local import keeps analytics-only installs light
    except ImportError:
        return _CPU
    if torch.cuda.is_available():
        return _CUDA
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and bool(mps.is_available()):
        return _MPS
    return _CPU


def _pick_weights(cfg: AppConfig, device: str) -> tuple[str, str]:
    """Return ``(object_det_weights, pose_weights)`` for the resolved device."""
    m = cfg.models
    if device == _CPU:
        return m.object_det_cpu, m.pose_cpu
    return m.object_det, m.pose


class YoloDetector:
    """Loads the object + pose YOLO models and runs them per frame."""

    def __init__(self, cfg: AppConfig) -> None:
        from ultralytics import YOLO  # deferred so analytics tests don't pull it in

        self._cfg = cfg
        self._device = _resolve_device(cfg.inference.device)
        self._half = bool(cfg.inference.half) and self._device == _CUDA
        obj_w, pose_w = _pick_weights(cfg, self._device)
        self._object_model = YOLO(obj_w)
        self._pose_model = YOLO(pose_w)
        self._person_cls = cfg.detection.person_class_id
        self._phone_cls = cfg.detection.phone_class_id
        self._laptop_cls = cfg.detection.laptop_class_id

    @property
    def device(self) -> str:
        return self._device

    @property
    def object_model(self) -> Any:
        return self._object_model

    def precision_kwargs(self) -> dict[str, Any]:
        """FP16 request for predict/track, or empty on CPU/FP32.

        Current Ultralytics deprecated the ``half`` flag in favour of
        ``quantize`` (``quantize=16`` == FP16); mapping it here keeps the
        per-frame deprecation warning out of the hot path. ``inference.half``
        stays the config switch.
        """
        return {"quantize": 16} if self._half else {}

    def warmup(self) -> None:
        """Run one inference per model so the first real frame doesn't stall.

        The first CUDA/cuDNN call pays kernel autotuning and allocator setup;
        doing it once here keeps that cost out of the live loop's FPS.
        """
        side = self._cfg.inference.imgsz
        blank = np.zeros((side, side, 3), dtype=np.uint8)
        self.detect_objects(blank)
        self.detect_pose(blank)

    def detect_objects(self, frame: np.ndarray) -> ObjectDetections:
        """Run object detection and filter down to person + phone classes."""
        results = self._object_model.predict(
            source=frame,
            imgsz=self._cfg.inference.imgsz,
            conf=self._cfg.inference.object_conf,
            device=self._device,
            verbose=False,
            **self.precision_kwargs(),
        )
        return self._filter_objects(results)

    def detect_devices(
        self, crop: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Run the object model on a crop, keep only phone + laptop classes.

        Used by the tiled-inference path in :class:`pydamon.pipeline.Pipeline`.
        Returns ``(boxes_xyxy, scores, kinds)`` in crop-local coordinates;
        the caller is responsible for remapping boxes back to full-frame
        coordinates with :func:`pydamon.vision.tiling.remap_boxes`.
        """
        results = self._object_model.predict(
            source=crop,
            imgsz=self._cfg.inference.imgsz,
            conf=self._cfg.inference.object_conf,
            device=self._device,
            classes=[self._phone_cls, self._laptop_cls],
            verbose=False,
            **self.precision_kwargs(),
        )
        xyxy, scores, cls = _unpack_boxes(results)
        kinds: list[str] = []
        keep_rows: list[int] = []
        for i in range(xyxy.shape[0]):
            c = int(cls[i])
            if c == self._phone_cls:
                kinds.append("phone")
                keep_rows.append(i)
            elif c == self._laptop_cls:
                kinds.append("laptop")
                keep_rows.append(i)
        if not keep_rows:
            return (
                np.zeros((0, 4), dtype=np.float64),
                np.zeros((0,), dtype=np.float64),
                [],
            )
        return xyxy[keep_rows], scores[keep_rows], kinds

    def detect_pose(self, frame: np.ndarray) -> PoseDetections:
        """Run pose estimation and return boxes + scores + 17-keypoint array."""
        results = self._pose_model.predict(
            source=frame,
            imgsz=self._cfg.inference.imgsz,
            conf=self._cfg.inference.pose_conf,
            device=self._device,
            verbose=False,
            **self.precision_kwargs(),
        )
        return self._extract_pose(results)

    # -------------------------------------------------------------- helpers

    def _filter_objects(self, results: Any) -> ObjectDetections:
        xyxy, scores, cls = _unpack_boxes(results)
        person_mask = cls == self._person_cls
        phone_mask = cls == self._phone_cls
        return ObjectDetections(
            person_boxes=xyxy[person_mask],
            person_scores=scores[person_mask],
            phone_boxes=xyxy[phone_mask],
            phone_scores=scores[phone_mask],
        )

    def _extract_pose(self, results: Any) -> PoseDetections:
        xyxy, scores, _cls = _unpack_boxes(results)
        kps = _unpack_keypoints(results)
        return PoseDetections(boxes=xyxy, scores=scores, keypoints=kps)


def _first_result(results: Any) -> Any:
    """Return the first per-image result object from a YOLO predict call."""
    seq = list(results)
    if not seq:
        raise RuntimeError("YOLO returned no results for the frame")
    return seq[0]


def _unpack_boxes(results: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    res = _first_result(results)
    boxes = getattr(res, "boxes", None)
    if boxes is None or boxes.xyxy is None or len(boxes) == 0:
        return (
            np.zeros((0, 4), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            np.zeros((0,), dtype=np.int64),
        )
    xyxy = np.asarray(boxes.xyxy.cpu().numpy(), dtype=np.float64)
    scores = np.asarray(boxes.conf.cpu().numpy(), dtype=np.float64)
    cls = np.asarray(boxes.cls.cpu().numpy(), dtype=np.int64)
    return xyxy, scores, cls


def _unpack_keypoints(results: Any) -> np.ndarray:
    res = _first_result(results)
    kp = getattr(res, "keypoints", None)
    if kp is None or kp.data is None:
        return np.zeros((0, 17, 3), dtype=np.float64)
    data = np.asarray(kp.data.cpu().numpy(), dtype=np.float64)
    if data.ndim != 3 or data.shape[-1] != 3:
        raise RuntimeError(f"Unexpected keypoints shape from YOLO: {data.shape}")
    return data


def resolved_device(cfg: AppConfig) -> str:
    """Public view of the backend that will actually be used.

    Resolves ``inference.device`` the same way :class:`YoloDetector` does
    (``"auto"`` → CUDA → MPS → CPU) without constructing a detector or
    importing ultralytics, so the startup banner and tests can report the
    real device cheaply.
    """
    return _resolve_device(cfg.inference.device)


def resolved_weights(cfg: AppConfig, device: str | None = None) -> tuple[str, str]:
    """Public ``(object_weights, pose_weights)`` for the resolved device.

    When ``device`` is omitted it is resolved from the config. On CPU the
    ``*_cpu`` (nano) weights are returned — this is the function that makes
    the ``--device cpu`` fallback observable and testable.
    """
    dev = device if device is not None else resolved_device(cfg)
    return _pick_weights(cfg, dev)


def weights_exist(cfg: AppConfig) -> bool:
    """True iff the CPU weight files for both models are on disk.

    Used only by the smoke test to decide whether to skip; runtime loading
    delegates to Ultralytics (which will auto-download otherwise).
    """
    return Path(cfg.models.object_det_cpu).exists() and Path(cfg.models.pose_cpu).exists()
