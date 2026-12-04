# PY-DAMON

**An AI assistant that helps a human watch an exam hall for cheating — it never accuses anyone on its own.**

PY-DAMON watches a live camera feed of an exam room and quietly looks for one thing: **phones and laptops being used near students**. When it notices something, it raises a flag for the **human supervisor (the proctor)** to look at. The proctor always makes the final call — PY-DAMON only points; it never decides.

Think of it as a second pair of eyes that never blinks, sorting the room into three simple levels:

| Level | Meaning |
| --- | --- |
| 🟢 **NORMAL** | Nothing unusual. |
| 🟡 **REVIEW** | Worth a glance — a device may be nearby, or a student keeps looking around. |
| 🔴 **CHEATING RISK** | Strong, sustained signal. The proctor should check now. |

A student can **never** jump straight to 🔴 from a single frame — it takes sustained evidence over time. Every level is an *attention priority*, not a verdict.

> **Repo:** https://github.com/alphabassgui/pydamon_

---

## Table of contents

- [What you get](#what-you-get)
- [Quick start (5 minutes)](#quick-start-5-minutes)
- [The operator console](#the-operator-console)
- [How it works (under the hood)](#how-it-works-under-the-hood)
- [Requirements](#requirements)
- [Configuration & tuning](#configuration--tuning)
- [Evidence capture](#evidence-capture)
- [Fine-tuning for your own room](#fine-tuning-for-your-own-room)
- [Project layout](#project-layout)
- [Development](#development)
- [Limitations & roadmap](#limitations--roadmap)

---

## What you get

- **Real-time detection** of phones and laptops near students, from a webcam or CCTV camera.
- **A human-in-the-loop design** — it flags, the proctor decides. It never auto-accuses.
- **A browser dashboard** (the "operator console") showing the live annotated video, a queue of incidents sorted by risk, and sliders to tune sensitivity on the fly.
- **Automatic evidence** — when something escalates, it saves a log entry and a short video clip, so there's a reviewable record.
- **Runs on your own machine** — no cloud upload; the footage stays local.

---

## Quick start (5 minutes)

You need **Python 3.11 or newer**. A webcam is enough to try it.

**1. Set up the environment**

```bash
python -m venv venv

# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

pip install -r requirements.txt
```

> The AI model files (`yolo11*.pt`) download themselves the first time you run it — you don't need to fetch anything manually.

**2. Run it on your webcam, with the dashboard**

```bash
python -m pydamon.main --source 0 --show-hud --web
```

**3. Open the dashboard**

Go to **http://localhost:8000** in your browser. That's it.

Press `q` in the camera window (or `Ctrl+C` in the terminal) to stop.

**Other camera sources:**

```bash
# A recorded video file:
python -m pydamon.main --source path/to/exam.mp4 --show-hud

# A CCTV / IP camera over RTSP:
python -m pydamon.main --source "rtsp://user:pass@192.168.1.50:554/stream1" --web
```

> Have a GPU? See [Requirements](#requirements) for the faster CUDA setup. Want to bundle it for a non-technical user to download and double-click? See [`packaging/README.md`](packaging/README.md).

---

## The operator console

This is the dashboard the proctor actually uses. Open **http://localhost:8000** on the same machine after starting with `--web`.

**What's on screen:**
- **Left:** the live video with boxes drawn around students and detected devices.
- **Right:** a list of incidents (sorted by risk and colour-coded), live counts of NORMAL / REVIEW / CHEATING RISK, and three **sliders** to make it more or less sensitive while it runs.

> Slider changes affect the **current session only** — they are not saved to the config file. To keep a setting, see "Make a tuning permanent" below.

### Watch it from your phone (same WiFi)

The server is reachable from other devices on the same network:

1. On the host computer, find its IP address — on Windows run `ipconfig` and read the IPv4 address (e.g. `192.168.1.23`).
2. On your phone's browser, go to `http://192.168.1.23:8000`.

### Use your phone *as* the camera (WiFi)

1. Install an **IP-webcam app** (e.g. "IP Webcam" on Android). Start it — it shows a stream URL like `http://PHONE_IP:8080/video`.
2. On the same WiFi, run:
   ```bash
   python -m pydamon.main --source "http://PHONE_IP:8080/video" --web
   ```

> **Bluetooth won't work for this** — it can't carry live video. Use WiFi, or a USB / RTSP camera.

### Make a tuning permanent

Grab a ready-to-paste snippet of the current slider values and copy it into `config/default.yaml`:

```bash
curl http://localhost:8000/calibration/export
```

---

## How it works (under the hood)

For the technically curious, here's the pipeline from camera to dashboard:

```
camera ─▶ StreamReader ─▶ YOLO detect + pose ─▶ ByteTrack ─▶ device→student ─▶ risk engine ─▶ HUD + web + evidence
         (threaded)       (phones/laptops,      (stable IDs)  (presence-based)  (gradual,       (MJPEG/WS,
                           body keypoints)                                       hysteretic)      SQLite + MP4)
```

- **Detection** — a YOLO object model finds people, phones, and laptops; a YOLO pose model finds body keypoints. Each person gets a stable tracking ID from ByteTrack.
- **Association (presence-based)** — each detected device is attributed to the **nearest student**, measured by distance to their body and normalised by body size so front and back rows are judged fairly. A visible hand is *not* required.
- **Scoring** — suspicion builds up while a device stays near a student and fades when it doesn't. A built-in smoothing rule (hysteresis) means a single frame can **never** promote someone straight to CHEATING RISK — it takes sustained evidence.
- **"Looking around" signal** — using the head and eye keypoints the pose model already produces, PY-DAMON also notices when a student's head is turned off-centre. On its own, this can raise someone to **REVIEW** (amber) at most — never to CHEATING RISK. Reaching CHEATING RISK requires the device signal to be the active driver. The dashboard shows the reason (`DEVICE` or `LOOKING AROUND`).
- **Evidence** — entering REVIEW or CHEATING RISK writes a row to a SQLite database; entering CHEATING RISK also saves a short video clip. All saving and network work runs on background threads, so it never slows the live video.

---

## Requirements

- **Windows, Linux, or macOS**, with **Python 3.11+**.
- **GPU (recommended for smooth real-time):** an NVIDIA GPU with a CUDA-enabled PyTorch build. On newer Blackwell cards (RTX 50-series) use the CUDA 12.8+ wheels (`cu128`). Install the matching PyTorch build from https://pytorch.org **before** `requirements.txt`.
- **No GPU?** It still runs on CPU with the smaller `yolo11n` models (`--device cpu`), just slower.
- Model weights download automatically on first run; they aren't stored in the repo.

**Dev / test tools** (only if you're contributing):

```bash
pip install -r requirements-dev.txt   # ruff, mypy, pytest, httpx
```

---

## Configuration & tuning

Every setting lives in `config/default.yaml`, checked on load by Pydantic (a stray or misspelled key fails loudly instead of being silently ignored).

The biggest levers for **accuracy vs. speed**:

| Setting | What it does | Trade-off |
| --- | --- | --- |
| `inference.imgsz` | Higher (960/1280) spots phones further away | More GPU memory, lower FPS |
| `inference.object_conf` | Lower (~0.22) catches fainter phones | More false alarms |
| `models.object_det` | Bigger model = better detection | Slower |
| `inference.detect_every_n` | `1` = check every frame; `N` = check every Nth frame | Responsiveness vs. speed |
| `inference.tiling.enabled` | Re-scans the frame in tiles to catch small/distant phones | Much slower; pair with a GPU |
| `spatial.tau_presence` | How close a device must be to count | Lower = fewer false flags in a packed hall |
| `temporal.alpha_gain` / `beta_decay` | How fast risk rises / falls | Sensitivity vs. stability |

The defaults favour **catching things** over raw speed. If it's too slow, the quickest wins are: drop `imgsz` to 640, set `detect_every_n: 2`, or use the smaller `yolo11s.pt` model.

Not sure if the camera or the GPU is your bottleneck? Run:

```bash
python scripts/diagnose_perf.py --source 0
```

> Good lighting helps more than any setting — a dark room both hides small phones and slows the camera down.

---

## Evidence capture

When enabled (the default), PY-DAMON writes, during a run:

- `data/events.db` — a SQLite row each time a student **enters** REVIEW or CHEATING RISK.
- `data/clips/…mp4` — a short before-and-after clip when a student enters CHEATING RISK (one per escalation).

Both folders are git-ignored. Peek at the log with:

```bash
python -c "import sqlite3;print(*sqlite3.connect('data/events.db').execute('select ts,track_id,state,risk,clip_path from events').fetchall(),sep=chr(10))"
```

Clip length, cooldown, and paths are all tunable under `evidence:` in the config.

---

## Fine-tuning for your own room

A general-purpose model misses small, distant phones in a real hall. The single biggest accuracy gain is training the detector on footage from **your own camera and room**. The tools for that are included:

1. Record and label frames into `datasets/exam/…` (layout in [`datasets/README.md`](datasets/README.md)).
2. Adjust `config/finetune.yaml` if needed.
3. Train:
   ```bash
   python scripts/train.py
   ```

It checks your dataset first, trains, then prints the new model file and how to point `config/default.yaml` at it for live use.

---

## Project layout

```
pydamon/
  analytics/    pure logic: scoring, device→student association   (no camera/IO code)
  vision/       YOLO detector + ByteTrack tracker + pose assembly
  ingestion/    threaded camera reader (drops stale frames, reconnects)
  ui/           the on-screen HUD overlay
  storage/      non-blocking event log + clip recorder
  server/       the web operator console (video stream + live updates)
  pipeline.py   wires one per-frame step together
  runtime.py    startup banner + friendly error / calibration helpers
  training.py   fine-tuning helpers
  main.py       command-line entry point + live loop
config/           default.yaml (live settings) + finetune.yaml (training)
web/              the operator console UI
landing/          the PY-DAMON marketing website (Next.js)
docs/             static landing page (GitHub Pages)
datasets/         where fine-tuning footage + labels go
scripts/          perf diagnostic + fine-tune runner
tests/            headless unit tests
packaging/        build a downloadable zip + Windows launcher
```

---

## Development

Before every change, the project must pass three checks:

```bash
python -m ruff check .     # style / lint
python -m mypy pydamon     # type checking
python -m pytest -q        # tests
```

Conventions: Python 3.11+ with full type annotations, PEP 8 (100-column), no magic numbers (every threshold lives in the config), and `pydamon/analytics/*` stays free of camera/IO code so tests run without a GPU or display.

---

## Limitations & roadmap

- A general model on a webcam in a dim room **will miss** small, distant phones. Reliable hall-scale detection needs good lighting, a decent camera, a larger model at higher resolution, and — most of all — a detector **fine-tuned on real exam footage**.
- **Tiled inference** (catches small devices) is built in but off by default, because it's slow.
- The **fine-tuning tools** are ready; the remaining work is collecting and labelling real exam footage to train on.

---

*Built iteratively, one reviewed slice at a time, with a lint / type / test gate on every change.*
