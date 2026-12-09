@echo off
title ORION - Setup
cd /d "%~dp0"

echo === ORION setup ===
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

echo Starting Ollama if needed...
powershell -NoProfile -Command "if (-not (Test-NetConnection 127.0.0.1 -Port 11434 -InformationLevel Quiet -WarningAction SilentlyContinue)) { Start-Process ollama -ArgumentList 'serve' -WindowStyle Minimized; Start-Sleep 4 }"

echo Downloading language model (~2.2 GB)...
ollama pull huihui_ai/llama3.2-abliterate:3b || (pause & exit /b 1)

echo Downloading image model (~4 GB)...
venv\Scripts\python.exe download_models.py || (pause & exit /b 1)

echo.
echo Setup complete. Double-click run.bat to start ORION.
pause
