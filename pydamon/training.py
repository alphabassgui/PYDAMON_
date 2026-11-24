"""Pure helpers for the YOLO fine-tuning workflow (``scripts/train.py``).

Everything here is headless and ultralytics-free at import time so it can be
unit-tested without a GPU, a dataset, or the training stack:

* :func:`build_train_kwargs` — turn a :class:`TrainingConfig` into the keyword
  arguments passed to ``ultralytics.YOLO(...).train(**kwargs)``,
* :func:`dataset_data_yaml` — generate an ultralytics dataset descriptor,
* :func:`verify_dataset_layout` — check the expected image/label folders exist
  and are populated before a run,
* :func:`resolve_best_weights` — where the best checkpoint lands after training.

The thin CLI in ``scripts/train.py`` owns the actual ultralytics call.
"""

from __future__ import annotations

from pathlib import Path

from pydamon.config_schema import TrainingConfig
from pydamon.vision.detector import _resolve_device

# Default PYDAMON_ dataset classes. Fine-tuning uses a purpose-built dataset,
# so these are the labels you annotate — not the COCO ids the stock model uses.
DEFAULT_CLASS_NAMES: dict[int, str] = {
    0: "person",
    1: "phone",
    2: "laptop",
    3: "tablet",
}

# Ultralytics writes the best checkpoint here under <project>/<name>/.
_WEIGHTS_SUBDIR = "weights"
_BEST_WEIGHTS_NAME = "best.pt"

# Subfolders an ultralytics-style detection dataset must provide.
_REQUIRED_SUBDIRS = (
    "images/train",
    "images/val",
    "labels/train",
    "labels/val",
)
# Of those, the ones that must also be non-empty for a usable run.
_MUST_BE_POPULATED = ("images/train", "labels/train")


def _ultralytics_device(resolved: str) -> int | str:
    """Map a resolved backend to what ``train(device=...)`` expects.

    ``"cuda"`` becomes ``0`` (first GPU) — the value ultralytics accepts across
    versions; ``"mps"`` and ``"cpu"`` pass through as-is.
    """
    return 0 if resolved == "cuda" else resolved


def build_train_kwargs(cfg: TrainingConfig) -> dict[str, object]:
    """Build the ``YOLO(base_weights).train(**kwargs)`` keyword arguments.

    ``device: auto`` is resolved the same way the live detector resolves it
    (CUDA → MPS → CPU). The remaining keys map 1:1 to long-stable ultralytics
    ``train`` arguments.
    """
    device = _ultralytics_device(_resolve_device(cfg.device))
    return {
        "data": cfg.data,
        "epochs": cfg.epochs,
        "imgsz": cfg.imgsz,
        "batch": cfg.batch,
        "device": device,
        "patience": cfg.patience,
        "project": cfg.project,
        "name": cfg.name,
        "seed": cfg.seed,
    }


def dataset_data_yaml(
    root: str | Path, names: dict[int, str] | None = None
) -> str:
    """Return an ultralytics dataset descriptor (``data.yaml``) as text.

    ``root`` is the dataset root containing ``images/{train,val}`` and
    ``labels/{train,val}``; ``names`` maps class id → label (defaults to the
    PYDAMON_ person/phone/laptop/tablet classes).
    """
    class_names = names if names is not None else DEFAULT_CLASS_NAMES
    lines = [
        "# PYDAMON_ dataset descriptor (ultralytics format)",
        f"path: {Path(root).as_posix()}",
        "train: images/train",
        "val: images/val",
        "names:",
    ]
    lines.extend(f"  {idx}: {label}" for idx, label in sorted(class_names.items()))
    return "\n".join(lines) + "\n"


def verify_dataset_layout(root: str | Path) -> list[str]:
    """Return a list of problems with the dataset at ``root`` (empty = ok).

    Checks the four required ``images``/``labels`` subfolders exist and that
    the training image/label folders are non-empty, so a run fails fast with a
    clear list instead of deep inside ultralytics.
    """
    base = Path(root)
    problems: list[str] = []
    if not base.is_dir():
        return [f"dataset root does not exist: {base}"]
    for sub in _REQUIRED_SUBDIRS:
        if not (base / sub).is_dir():
            problems.append(f"missing folder: {sub}")
    for sub in _MUST_BE_POPULATED:
        folder = base / sub
        if folder.is_dir() and not any(folder.iterdir()):
            problems.append(f"folder is empty: {sub}")
    return problems


def resolve_best_weights(project: str | Path, name: str) -> Path:
    """Path to the best checkpoint ultralytics writes: ``<project>/<name>/weights/best.pt``."""
    return Path(project) / name / _WEIGHTS_SUBDIR / _BEST_WEIGHTS_NAME
