# PYDAMON_

**Real-time computer-vision anti-cheating monitor for exam halls.**

PYDAMON_ watches a live camera feed, detects phones and laptops near students,
scores suspicion over time, and surfaces a `NORMAL → REVIEW → CHEATING RISK`
priority level for a **human proctor**. It never auto-accuses — every state is an
*attention priority*, not a verdict. A browser operator console shows the
annotated feed, a live incident queue, and on-the-fly calibration; evidence
(an event log + video clips) is captured automatically.

- **Repo:** https://github.com/alphabassgui/pydamon_

---

## How it works

```
camera ─▶ StreamReader ─▶ YOLO detect + pose ─▶ ByteTrack ─▶ device→student ─▶ risk engine ─▶ HUD + web + evidence
         (threaded)       (phones/laptops,      (stable IDs)  (presence-based)  (gradual,       (MJPEG/WS,
                           body keypoints)                                       hysteretic)      SQLite + MP4)
```

- **Detection** — a YOLO object model finds people, phones, and laptops; a YOLO
  pose model finds body keypoints. Persons get stable track IDs from ByteTrack.
- **Association (presence-based)** — each detected device is attributed to the
  **nearest student** by distance to their bounding box, normalized by body
  scale so front and back rows are judged fairly. A visible wrist is *not*
  required.
- **Scoring** — suspicion accumulates while a device is near a student and
  decays otherwise, projected onto a hysteretic three-state machine. A single
  frame can **never** jump a student straight to CHEATING RISK — escalation
  takes sustained evidence.
- **Head-turn signal ("looking around")** — a pure estimator reads the nose
  and eye/ear keypoints the pose model already emits, and raises an
  independent per-frame suspicion when a student's head is turned off the
  midline. It is folded into the same gradual accumulator via
  `I = max(I_device, head_weight * h)`, so hysteresis still rules out
  single-frame jumps. **REVIEW-cap policy:** a head turn alone can escalate
  a student up to **REVIEW** (amber) but never to **CHEATING RISK** — the
  CHEATING promotion requires the device signal to be the active driver.
  The HUD callout and `/ws` payload surface a `reason` (`DEVICE` or
  `LOOKING AROUND`).
- **Evidence** — on entering REVIEW or CHEATING RISK an event row is written to
  SQLite; on entering CHEATING RISK a pre/post-roll MP4 clip is saved. All disk
  and network IO runs on background threads, never on the frame loop.

---

## Requirements

- **Windows / Linux / macOS**, **Python 3.11+**.
- **GPU (recommended):** an NVIDIA GPU with a CUDA-enabled PyTorch build gives
  real-time FPS. On Blackwell cards (e.g. RTX 50-series) use CUDA 12.8+ wheels
  (`cu128`). Without a GPU it still runs on CPU using the smaller `yolo11n`
  models (set `--device cpu`), but slowly.
- Model weights (`yolo11*.pt`) are **downloaded automatically** by Ultralytics
  on first run; they are not committed to the repo.

---

## Install

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

pip install -r requirements.txt       # runtime
pip install -r requirements-dev.txt   # dev + test tools (ruff, mypy, pytest, httpx)
```

> For a CUDA GPU, install the matching PyTorch build from https://pytorch.org
> (e.g. the `cu128` index for Blackwell) **before** `requirements.txt`, so a
> GPU-enabled `torch` is used instead of the CPU default.

Installing the project (`pip install -e .`) also exposes a `pydamon` command,
equivalent to `python -m pydamon` / `python -m pydamon.main`. To **package it
for someone else to download and run** (zip + one-click Windows setup), and for
**CCTV / RTSP** deployment notes, see [`packaging/README.md`](packaging/README.md).

---

## Run

```bash
# Local webcam, OpenCV window + web console:
python -m pydamon.main --source 0 --show-hud --web

# Headless (no desktop window) — stream + console still work:
python -m pydamon.main --source 0 --no-show-hud --web

# A recorded video file:
python -m pydamon.main --source path\to\exam.mp4 --show-hud

# An RTSP CCTV camera:
python -m pydamon.main --source "rtsp://user:pass@192.168.1.50:554/stream1" --web
```

**Keys in the OpenCV window:** `q` quit · `f` toggle fullscreen · `Ctrl+C` also
exits cleanly.

**Flags:** `--source` (camera index, file path, or stream URL) · `--web` (start
the operator console) · `--show-hud/--no-show-hud` · `--device auto|cuda|cpu|mps`
· `--config` (path to a YAML config).

### Startup banner & graceful errors

On launch PYDAMON_ prints a banner summarising the **resolved** config — source
and kind, the device actually selected (and, for `auto`, what was requested),
the object/pose weights in use, `imgsz`, tiling on/off, detection stride, the
web URL, and evidence paths. `--device cpu` is confirmed here: the banner shows
the `*_cpu` (nano) weights it swapped in.

Common startup problems exit with a clear one-line message instead of a Python
traceback:
- a missing or malformed `--config`;
- a camera/file/stream that won't open (a missing video file is fatal; a live
  camera or RTSP stream is a warning — the reader keeps reconnecting);
- a failed model/weights load;
- a web port that's already in use (`--web`) — close the other process or
  change `server.port`.

---

## The operator console (`--web`)

Open **http://localhost:8000** on the same machine.

### View it from your phone (same WiFi)

The server binds `0.0.0.0`, so any device on the same network can open it:

1. On the host machine find its LAN IP — `ipconfig` on Windows (the IPv4
   address, e.g. `192.168.1.23`).
2. On your phone's browser go to `http://192.168.1.23:8000`.

The console has:
- **Left** — the annotated MJPEG feed (`/stream.mjpg`).
- **Right** — an incident queue (sorted by risk, colored by state), live
  NORMAL/REVIEW/CHEATING counts, and three **calibration sliders**
  (`alpha_gain`, `beta_decay`, presence τ) that live-tune the running engine via
  `POST /calibration`. A WebSocket (`/ws`) pushes the status payload every
  `server.ws_interval_s` seconds.

> Calibration changes affect the **running** session only; they are not written
> back to `config/default.yaml`.

To make a live-tuned setting permanent, fetch a paste-ready snippet of the
current scalars and copy it into `config/default.yaml`:

```bash
curl http://localhost:8000/calibration/export
# temporal:
#   alpha_gain: 31
#   beta_decay: 7
# spatial:
#   tau_presence: 1.5
```

### Use your phone as the camera (WiFi)

PYDAMON_'s `--source` accepts any stream URL, so your phone's camera can be the
input over WiFi:

1. Install an **IP-webcam app** on the phone (e.g. "IP Webcam" on Android, or an
   equivalent on iOS). Start the server in the app; it shows a stream URL,
   typically an MJPEG endpoint like `http://PHONE_IP:8080/video`.
2. On the same WiFi, run:
   ```bash
   python -m pydamon.main --source "http://PHONE_IP:8080/video" --web
   ```

> **Bluetooth is not supported for this** — it doesn't have the bandwidth for a
> live video stream. Use WiFi (the app above), or a USB/RTSP camera.

---

## Configuration & tuning

Every tunable lives in `config/default.yaml`, validated by Pydantic
(`pydamon/config_schema.py`, `extra="forbid"` — a stray key fails loudly).

**Detection accuracy vs. speed** — the biggest levers:

| Key | Effect | Trade-off |
| --- | --- | --- |
| `inference.imgsz` | Higher (960/1280) detects phones further away | More GPU/VRAM, lower FPS |
| `inference.object_conf` | Lower (~0.22) catches fainter phones | More false positives |
| `models.object_det` | Bigger model (`yolo11m`/`yolo11l`) = better recall | Slower |
| `inference.detect_every_n` | `1` = detect every frame (most responsive); `N` = run models every Nth frame and coast between (faster) | Detection refresh vs. FPS |
| `inference.tiling.enabled` | Rerun device detection over `rows*cols` overlapping tiles at full resolution — recovers small/distant phones + laptops the single-pass misses | Runs the object model `rows*cols` times per frame; pair with higher `detect_every_n` and/or a GPU. Persons/ByteTrack FPS unaffected. |
| `spatial.tau_presence` | How near a device must be to a student to count | Lower = fewer false flags in a packed hall |
| `temporal.alpha_gain` / `beta_decay` | How fast risk climbs / falls | Sensitivity vs. stability |

The shipped defaults favour **sensitivity** (imgsz 960, `yolo11m`, conf 0.22,
every-frame). If FPS is too low, the quickest wins are: lower `imgsz` to 640,
set `detect_every_n: 2`, or switch `object_det` back to `yolo11s.pt`.

**Find your bottleneck** (camera vs. GPU) before tuning blindly:

```bash
python scripts/diagnose_perf.py --source 0
```

> Good lighting matters more than any setting: a dark room both blurs small
> phones and makes the webcam raise exposure time, which drops capture FPS
> independently of the GPU.

---

## Evidence capture

With `evidence.enabled: true` (default), during a run PYDAMON_ writes:

- `data/events.db` — a SQLite row each time a student **enters** REVIEW or
  CHEATING RISK (`ts, track_id, state, risk, clip_path`).
- `data/clips/track<id>_<ms>.mp4` — a pre+post-roll clip when a student enters
  CHEATING RISK (with a per-track cooldown so you get one clip per escalation).

Both paths are git-ignored. Inspect the log with:

```bash
python -c "import sqlite3;print(*sqlite3.connect('data/events.db').execute('select ts,track_id,state,risk,clip_path from events').fetchall(),sep=chr(10))"
```

Tunables under `evidence:` — `clip_pre_seconds`, `clip_post_seconds`,
`clip_fps`, `clip_cooldown_seconds`, `db_path`, `clips_dir`.

---

## Fine-tuning the detector

A stock COCO model misses small/distant phones in a real hall. The biggest
accuracy win is fine-tuning the device detector on footage from **your own
camera and room**. The scaffold for that lives in:

- `config/finetune.yaml` — training tunables (base weights, epochs, `imgsz`,
  batch, device), validated by `config_schema.TrainingConfig`.
- `datasets/` — where your labelled dataset goes (`datasets/README.md` has the
  expected layout and YOLO label format). Footage and labels are git-ignored.
- `scripts/train.py` — runs the fine-tune and reports the resulting checkpoint.

```bash
# 1. Label frames into datasets/exam/{images,labels}/{train,val}/  (see datasets/README.md)
# 2. Adjust config/finetune.yaml if needed
python scripts/train.py
```

The script verifies the dataset layout first, then trains. When it finishes it
prints the best checkpoint (`runs/finetune/exam/weights/best.pt`) and how to
point `config/default.yaml` (`models.object_det`) at it for live use.

---

## Project layout

```
pydamon/
  analytics/    pure logic: contracts, spatial association, temporal scoring  (no cv2/IO)
  vision/       YOLO detector + ByteTrack tracker + pose→track assembly
  ingestion/    threaded StreamReader (drop-stale, reconnect)
  ui/           OpenCV tactical HUD renderer
  storage/      non-blocking SQLite event log + MP4 clip recorder
  server/       FastAPI operator console (MJPEG + WebSocket + calibration)
  pipeline.py   wires one per-frame step together
  runtime.py    startup banner, graceful-error + calibration-export helpers
  training.py   pure helpers for the fine-tuning workflow
  main.py       CLI entry point + live loop
config/default.yaml   all live-monitor tunables
config/finetune.yaml  fine-tuning tunables
web/index.html        the operator console UI
datasets/             fine-tuning dataset layout + docs
scripts/              perf diagnostic + fine-tune runner (train.py)
tests/                headless unit tests
```

---

## Development

The project gates on three checks (same ones the `proof` plugin runs):

```bash
python -m ruff check .
python -m mypy pydamon
python -m pytest -q
```

Conventions: Python 3.11+ with full type annotations, PEP 8 (100-col), no magic
numbers (every threshold in `config/default.yaml`), and `pydamon/analytics/*`
stays pure (no OpenCV/IO) so tests run without a GPU or display.

---

## Limitations & roadmap

- A stock COCO detector on a webcam in a dim room will miss small, distant
  phones. Robust hall-scale detection needs good lighting, a high-res camera, a
  larger model at high `imgsz`, and a detector **fine-tuned on real exam
  footage**. **Tiled inference** is now built in — set
  `inference.tiling.enabled: true` to rerun device detection over overlapping
  tiles of the full-resolution frame (it is off by default because it runs the
  object model `rows*cols` times per frame). The **fine-tuning scaffold** is now
  in place (`scripts/train.py`, `config/finetune.yaml`, `datasets/`) — see
  [Fine-tuning the detector](#fine-tuning-the-detector); the remaining step is
  collecting and labelling real exam footage to train on.

---

Built iteratively, one gate-green slice at a time, with a lint/type/test gate on
every change.
