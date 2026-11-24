# Packaging & distribution

How to turn PYDAMON_ into something another person can download and run, and how
to run it against a CCTV camera.

PYDAMON_ depends on PyTorch, OpenCV and ultralytics (large, partly native
libraries), so the dependable "downloadable" is a **zip + setup script**, not a
single `.exe`. See [Why not a single .exe](#why-not-a-single-exe) at the end.

## What the download is

A zip of this project folder, **excluding** throwaway/large directories:

- `venv/` (recreated on the target machine)
- `data/`, `runs/`, `datasets/*/images/`, `datasets/*/labels/`
- `.git/`

The end user unzips it, runs `setup.bat` once, then `run.bat` to start.

### Build the zip (on Windows, from the repo root)

```bat
powershell -Command "Compress-Archive -Path * -DestinationPath PYDAMON_.zip -Force"
```

(Delete/move `venv`, `data`, `runs` first, or zip from a clean clone so they
aren't included.)

## What the end user does

1. Install **Python 3.11+** from <https://www.python.org/downloads/> — tick
   *"Add python.exe to PATH"* during install.
2. Unzip `PYDAMON_.zip`.
3. Double-click **`packaging\windows\setup.bat`** (one time — creates the venv
   and installs everything; the first run downloads PyTorch and the YOLO
   weights, so it's a large download).
4. Double-click **`packaging\windows\run.bat`** to start, then open
   **<http://localhost:8000>** in a browser.

`run.bat` also takes a source argument:

```bat
run.bat 0                                      REM webcam index 0
run.bat "rtsp://user:pass@192.168.1.50:554/Streaming/Channels/101"   REM CCTV
```

## Using it with a CCTV camera

PYDAMON_ does **not** run inside the camera. An IP/CCTV camera exposes a video
stream (almost always **RTSP**); PYDAMON_ runs on a PC/mini-PC on the same
network and reads that stream:

```bat
run.bat "rtsp://user:pass@CAMERA_IP:554/..."
```

Find the exact RTSP URL in the camera's manual or app (the path differs by
brand). The proctor opens `http://THAT_PC_IP:8000` from any device on the LAN.
A wired camera + a machine with an NVIDIA GPU gives the smoothest result.

## NVIDIA GPU (optional, much faster)

`setup.bat` installs the default (CPU) PyTorch, which runs but is slow. For an
NVIDIA GPU, after `setup.bat`, install the CUDA build inside the venv — match
the index URL to your CUDA version (example for CUDA 12.8):

```bat
call venv\Scripts\activate
pip uninstall -y torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

Then `run.bat` will use the GPU automatically (the startup banner shows the
resolved device).

## Why not a single .exe

A one-file/one-folder PyInstaller build of a CUDA + PyTorch + ultralytics app is
possible but fragile: the bundle is very large (often 2–5+ GB), PyInstaller
needs careful `--collect-all` handling for `torch`/`ultralytics`, and the target
machine still needs a matching NVIDIA driver. The zip + `setup.bat` approach
above is smaller and far more reliable. If a true double-click `.exe` is needed
later, it should be built and tested on a Windows machine as its own step.
