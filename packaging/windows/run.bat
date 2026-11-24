@echo off
REM ============================================================
REM  PYDAMON_ - start the monitor + web console (Windows)
REM  Usage:
REM    run.bat               -> default webcam (source 0)
REM    run.bat 0             -> webcam index 0
REM    run.bat "rtsp://user:pass@CAMERA_IP:554/..."   -> CCTV stream
REM  Then open the console in a browser:  http://localhost:8000
REM ============================================================
setlocal
cd /d "%~dp0..\.."

if not exist venv (
    echo [run] No venv found. Run setup.bat first.
    pause
    exit /b 1
)

call venv\Scripts\activate

set "SOURCE=%~1"
if "%SOURCE%"=="" set "SOURCE=0"

echo [run] Starting PYDAMON_ on source: %SOURCE%
echo [run] Open the console at http://localhost:8000  (Ctrl+C here to stop)
python -m pydamon.main --source "%SOURCE%" --web

pause
