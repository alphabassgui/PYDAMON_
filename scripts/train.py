"""Fine-tune the PYDAMON_ device detector on your own labelled exam footage.

Run (from the repo root, with the venv active):
    python scripts/train.py                      # uses config/finetune.yaml
    python scripts/train.py --config my.yaml

A stock COCO model misses small/distant phones in a real hall. Fine-tuning on
footage from your own camera + room is the biggest accuracy win (see §8 of the
handoff and datasets/README.md). This script wraps ultralytics training; all
tunables live in config/finetune.yaml, validated by config_schema.TrainingConfig.

Not part of the live app and not imported anywhere. After a run finishes it
prints the best checkpoint path and how to point config/default.yaml at it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as a plain script from the repo root (python scripts/train.py):
# put the repo root on sys.path so the `pydamon` package resolves.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pydamon.config_schema import load_training_config  # noqa: E402
from pydamon.training import (  # noqa: E402
    build_train_kwargs,
    resolve_best_weights,
    verify_dataset_layout,
)

_DEFAULT_CONFIG = "config/finetune.yaml"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="train")
    parser.add_argument(
        "--config",
        default=_DEFAULT_CONFIG,
        help=f"path to the fine-tuning YAML (default: {_DEFAULT_CONFIG})",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    try:
        cfg = load_training_config(args.config)
    except FileNotFoundError:
        print(f"[train] config file not found: {args.config}")
        return 1
    except Exception as exc:  # malformed YAML or failed validation
        print(f"[train] invalid config ({args.config}): {exc}")
        return 1

    kwargs = build_train_kwargs(cfg)

    print("=" * 56)
    print(" PYDAMON_  ·  fine-tune")
    print("-" * 56)
    print(f" base      : {cfg.base_weights}")
    print(f" data      : {cfg.data}")
    print(f" device    : {kwargs['device']}  (requested: {cfg.device})")
    print(f" epochs    : {cfg.epochs}   imgsz: {cfg.imgsz}   batch: {cfg.batch}")
    print(f" output    : {cfg.project}/{cfg.name}/")
    print("=" * 56)

    # The dataset descriptor points at the dataset root; verify that root's
    # layout before spinning up training.
    data_root = Path(cfg.data).resolve().parent
    problems = verify_dataset_layout(data_root)
    if problems:
        print(f"[train] dataset at {data_root} is not ready:")
        for problem in problems:
            print(f"        - {problem}")
        print("        See datasets/README.md for the expected layout.")
        return 1

    try:
        from ultralytics import YOLO  # deferred: heavy, GPU-only install
    except ImportError:
        print(
            "[train] ultralytics is not installed in this environment. "
            "Activate your venv and run: pip install -r requirements.txt"
        )
        return 1

    model = YOLO(cfg.base_weights)
    model.train(**kwargs)

    best = resolve_best_weights(cfg.project, cfg.name)
    print(f"\n[train] done. Best checkpoint: {best}")
    print(
        "[train] To use it live, set models.object_det (and object_det_cpu) in "
        f"config/default.yaml to '{best}', then run the monitor as usual."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
