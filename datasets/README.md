# Fine-tuning datasets

Fine-tuning the device detector on footage from **your own camera and room** is
the biggest accuracy win for hall-scale detection of small/distant phones (see
§8 of the handoff). This folder holds the dataset(s) you train on.
`config/finetune.yaml` points at one via its `data:` key; `scripts/train.py`
runs the training.

## Expected layout

A standard [ultralytics detection dataset](https://docs.ultralytics.com/datasets/detect/):

```
datasets/exam/
├── data.yaml            # descriptor (committed template; edit class names if needed)
├── images/
│   ├── train/           # .jpg/.png training frames
│   └── val/             # held-out validation frames
└── labels/
    ├── train/           # one .txt per training image (YOLO format)
    └── val/             # one .txt per validation image
```

The image/label files themselves are **git-ignored** — only `data.yaml` and this
README are tracked, so you never commit footage of real students.

## Label format

One `.txt` per image, same base name (`frame_0001.jpg` → `frame_0001.txt`), one
line per object:

```
<class_id> <x_center> <y_center> <width> <height>
```

All four box values are **normalised to 0–1** (fraction of image width/height).
Class ids match `data.yaml` `names` — by default `0 person`, `1 phone`,
`2 laptop`, `3 tablet`. An image with no objects gets an empty `.txt` (or none).

> **Tablets:** the stock COCO model has no "tablet" class, so tablets are only
> recognised *after* you fine-tune with them labelled. Box every tablet in your
> frames as class `3` so the trained model learns them. (Wiring the fine-tuned
> model — including the tablet class — into the live monitor is the integration
> step that follows training.)

Tools like [Label Studio](https://labelstud.io/) or
[Roboflow](https://roboflow.com/) can export directly in this format.

## Getting frames to label

To turn recorded footage into still images for labelling, use the extractor
(it saves one frame every N frames):

```bash
python scripts/extract_frames.py recording.mp4 --every 30 --out datasets/exam/images/train
python scripts/extract_frames.py held_out.mp4 --every 30 --out datasets/exam/images/val
```

Then load those images into your labelling tool, box the devices, and export
the `.txt` labels into the matching `labels/train` and `labels/val` folders.

## Running

```bash
# 1. Put labelled frames under datasets/exam/{images,labels}/{train,val}/
# 2. Check/adjust config/finetune.yaml (base_weights, epochs, imgsz, batch, device)
python scripts/train.py
```

The script verifies this layout first and fails with a clear list if anything
is missing. After training it prints the best checkpoint path
(`runs/finetune/exam/weights/best.pt`) and how to point `config/default.yaml`
at it for live use.
