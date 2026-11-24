"""Extract still frames from a video, ready for labelling.

Run (from the repo root, with the venv active):
    python scripts/extract_frames.py recording.mp4
    python scripts/extract_frames.py recording.mp4 --every 15 --max 300
    python scripts/extract_frames.py recording.mp4 --out datasets/exam/images/val

Turns recorded exam footage into evenly-spaced still images you can load into a
labelling tool (Label Studio / Roboflow) to draw person/phone/laptop/tablet
boxes — the first step toward a fine-tuning dataset (see datasets/README.md).

Selection logic lives in pydamon.frames (pure, tested); this script owns the
OpenCV video I/O. Not imported anywhere.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pydamon.frames import frame_filename, should_extract  # noqa: E402

_DEFAULT_EVERY = 30
_DEFAULT_OUT = "datasets/exam/images/train"
_DEFAULT_PREFIX = "frame"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="extract_frames")
    parser.add_argument("source", help="path to a video file to extract frames from")
    parser.add_argument(
        "--every",
        type=int,
        default=_DEFAULT_EVERY,
        help=f"keep one frame every N frames (default: {_DEFAULT_EVERY})",
    )
    parser.add_argument(
        "--max",
        type=int,
        default=None,
        help="stop after saving this many frames (default: no limit)",
    )
    parser.add_argument(
        "--out",
        default=_DEFAULT_OUT,
        help=f"output folder for the frames (default: {_DEFAULT_OUT})",
    )
    parser.add_argument(
        "--prefix",
        default=_DEFAULT_PREFIX,
        help=f"filename prefix for saved frames (default: {_DEFAULT_PREFIX})",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.every < 1:
        print(f"[extract] --every must be >= 1, got {args.every}")
        return 1

    source = Path(args.source)
    if not source.is_file():
        print(f"[extract] video file not found: {source}")
        return 1

    import cv2  # deferred: heavy, and keeps pydamon.frames import-light

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        print(
            f"[extract] could not open video: {source}. "
            "Check the file isn't corrupt and the codec is supported."
        )
        return 1

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[extract] {source} -> {out_dir}  (every {args.every} frames)")

    frame_index = 0
    saved = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if should_extract(frame_index, args.every):
                name = frame_filename(args.prefix, saved)
                cv2.imwrite(str(out_dir / name), frame)
                saved += 1
                if args.max is not None and saved >= args.max:
                    break
            frame_index += 1
    finally:
        cap.release()

    if saved == 0:
        print("[extract] no frames saved — is the video empty or unreadable?")
        return 1
    print(f"[extract] done: saved {saved} frame(s) to {out_dir}")
    print("[extract] Next: load these into a labelling tool and box the devices.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
