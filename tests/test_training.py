"""Unit tests for the fine-tuning scaffold (pure helpers + config).

Headless: no ultralytics, no GPU, no real dataset. Covers the training-kwarg
builder, the dataset-descriptor generator, dataset-layout verification, best-
weights resolution, and TrainingConfig loading/validation.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from pydamon.config_schema import TrainingConfig, load_training_config
from pydamon.training import (
    DEFAULT_CLASS_NAMES,
    build_train_kwargs,
    dataset_data_yaml,
    resolve_best_weights,
    verify_dataset_layout,
)

_BASE_FIELDS = {
    "base_weights": "yolo11m.pt",
    "data": "datasets/exam/data.yaml",
    "epochs": 100,
    "imgsz": 960,
    "batch": 8,
    "device": "cpu",
    "patience": 20,
    "project": "runs/finetune",
    "name": "exam",
    "seed": 0,
}


def _cfg(**overrides: object) -> TrainingConfig:
    return TrainingConfig(**{**_BASE_FIELDS, **overrides})  # type: ignore[arg-type]


# ------------------------------------------------------------ build_train_kwargs


def test_build_train_kwargs_maps_fields() -> None:
    kwargs = build_train_kwargs(_cfg(device="cpu"))
    assert kwargs == {
        "data": "datasets/exam/data.yaml",
        "epochs": 100,
        "imgsz": 960,
        "batch": 8,
        "device": "cpu",
        "patience": 20,
        "project": "runs/finetune",
        "name": "exam",
        "seed": 0,
    }


def test_build_train_kwargs_cuda_maps_to_zero() -> None:
    assert build_train_kwargs(_cfg(device="cuda"))["device"] == 0


def test_build_train_kwargs_auto_resolves_to_valid_device() -> None:
    assert build_train_kwargs(_cfg(device="auto"))["device"] in {0, "mps", "cpu"}


# ------------------------------------------------------------ dataset descriptor


def test_dataset_data_yaml_defaults_parse() -> None:
    parsed = yaml.safe_load(dataset_data_yaml("datasets/exam"))
    assert parsed["path"] == "datasets/exam"
    assert parsed["train"] == "images/train"
    assert parsed["val"] == "images/val"
    assert parsed["names"] == DEFAULT_CLASS_NAMES


def test_dataset_data_yaml_custom_names() -> None:
    parsed = yaml.safe_load(dataset_data_yaml("d", {0: "phone", 1: "laptop"}))
    assert parsed["names"] == {0: "phone", 1: "laptop"}


# ------------------------------------------------------------ layout verification


def test_verify_dataset_layout_missing_root() -> None:
    problems = verify_dataset_layout("/no/such/dataset/here")
    assert problems and "does not exist" in problems[0]


def test_verify_dataset_layout_reports_missing_folders(tmp_path: Path) -> None:
    problems = verify_dataset_layout(tmp_path)
    assert any("images/train" in p for p in problems)
    assert any("labels/val" in p for p in problems)


def test_verify_dataset_layout_reports_empty_train(tmp_path: Path) -> None:
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (tmp_path / sub).mkdir(parents=True)
    problems = verify_dataset_layout(tmp_path)
    assert any("empty" in p and "images/train" in p for p in problems)


def test_verify_dataset_layout_ok_when_populated(tmp_path: Path) -> None:
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (tmp_path / sub).mkdir(parents=True)
    (tmp_path / "images/train/f0.jpg").write_bytes(b"x")
    (tmp_path / "labels/train/f0.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    assert verify_dataset_layout(tmp_path) == []


# --------------------------------------------------------------- best weights


def test_resolve_best_weights() -> None:
    best = resolve_best_weights("runs/finetune", "exam")
    assert best == Path("runs/finetune/exam/weights/best.pt")


# --------------------------------------------------------------- config loading


def test_load_training_config_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "ft.yaml"
    path.write_text(yaml.safe_dump(_BASE_FIELDS), encoding="utf-8")
    cfg = load_training_config(path)
    assert cfg.base_weights == "yolo11m.pt"
    assert cfg.epochs == 100
    assert cfg.device == "cpu"


def test_shipped_finetune_config_is_valid() -> None:
    # The committed config/finetune.yaml must validate against the schema.
    cfg = load_training_config("config/finetune.yaml")
    assert cfg.imgsz > 0
    assert cfg.name


def test_batch_zero_rejected() -> None:
    with pytest.raises(ValidationError):
        _cfg(batch=0)


def test_batch_autosize_allowed() -> None:
    assert build_train_kwargs(_cfg(batch=-1))["batch"] == -1
