@echo off
title ORION AI - Setup
cd /d "%~dp0"

echo === ORION AI Setup ===
where python >nul 2>nul || (echo Python 3.10+ is required: https://www.python.org/downloads/ & pause & exit /b 1)
where ollama >nul 2>nul || (echo Ollama is required: https://ollama.com/download & pause & exit /b 1)

if not exist venv (
  echo Creating virtual environment...
  python -m venv venv || (pause & exit /b 1)
)

echo Installing PyTorch (CPU)...
venv\Scripts\python.exe -m pip install --disable-pip-version-check torch --index-url https://download.pytorch.org/whl/cpu || (pause & exit /b 1)

echo Installing Python packages...
venv\Scripts\python.exe -m pip install --disable-pip-version-check -r requirements.txt || (pause & exit /b 1)

echo Checking local image model...
venv\Scripts\python.exe download_models.py || (pause & exit /b 1)

echo.
echo Setup complete. Double-click run.bat or the ORION AI desktop shortcut to launch.
pause
