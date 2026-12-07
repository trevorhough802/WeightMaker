@echo off
REM WeightMaker first-time setup for Windows 11.
REM Creates a private Python environment in .venv and installs the core app packages.
setlocal
cd /d "%~dp0"

where py >nul 2>nul
if errorlevel 1 (
  echo Python was not found. Install Python 3.12 from https://www.python.org/downloads/windows/
  echo ^(tick "Add python.exe to PATH"^), then run setup.bat again.
  pause
  exit /b 1
)

echo This will download and install into "%~dp0.venv":
echo   PySide6, opencv-python, numpy, PyYAML  (about 250 MB)
echo Larger downloads (PyTorch with CUDA, Ultralytics, yt-dlp, models) are asked for later inside the app.
choice /c YN /m "Continue"
if errorlevel 2 exit /b 0

if not exist .venv (
  py -3.12 -m venv .venv 2>nul || py -3 -m venv .venv
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if errorlevel 1 (
  echo Installation failed. See the messages above.
  pause
  exit /b 1
)
echo.
echo Setup finished. Start the app with run.bat
pause
