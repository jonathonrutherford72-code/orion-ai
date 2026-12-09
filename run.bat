@echo off
title ORION - Private Neural System
cd /d "%~dp0"
rem Start Ollama's server if it isn't already listening
powershell -NoProfile -Command "if (-not (Test-NetConnection 127.0.0.1 -Port 11434 -InformationLevel Quiet -WarningAction SilentlyContinue)) { Start-Process ollama -ArgumentList 'serve' -WindowStyle Minimized; Start-Sleep 4 }"
echo Starting ORION on http://127.0.0.1:5000 ...
start "" http://127.0.0.1:5000
venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 5000
pause
