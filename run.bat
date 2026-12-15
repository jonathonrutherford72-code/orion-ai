@echo off
title ORION AI - Standalone Desktop App
cd /d "%~dp0"
set OLLAMA_FLASH_ATTENTION=1
set OLLAMA_KV_CACHE_TYPE=q8_0
if /i "%~1"=="--web" (
  venv\Scripts\python.exe desktop_app.py --web
  pause
  exit /b
)
start "" "venv\Scripts\pythonw.exe" "%~dp0desktop_app.py"
