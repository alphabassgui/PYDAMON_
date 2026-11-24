@echo off
REM ============================================================
REM  PYDAMON_ - one-time setup (Windows)
REM  Creates a virtual environment and installs dependencies.
REM  Run this once after unzipping. Needs Python 3.11+ and
REM  an internet connection (downloads PyTorch + YOLO weights).
REM ============================================================
setlocal
cd /d "%~dp0..\.."

where python >nul 2>nul
if errorlevel 1 (
    echo [setup] Python was not found on PATH.
    echo [setup] Install Python 3.11+ from https://www.python.org/downloads/
    echo [setup] and tick "Add python.exe to PATH" during install, then re-run setup.bat.
    pause
    exit /b 1
)

if not exist venv (
    echo [setup] Creating virtual environment in venv\ ...
    python -m venv venv
)

call venv\Scripts\activate
echo [setup] Upgrading pip...
python -m pip install --upgrade pip
echo [setup] Installing PYDAMON_ and dependencies (first run is a large download)...
pip install -r requirements.txt
pip install -e .

echo.
echo [setup] Done. Start PYDAMON_ by double-clicking run.bat
echo [setup] (For an NVIDIA GPU, see packaging\README.md for the CUDA PyTorch step.)
pause
