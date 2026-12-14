@echo off
title ORION AI - Unified Local Assistant
cd /d "%~dp0"
rem Stop any previous ORION AI instance still holding port 5050
powershell -NoProfile -Command "$pids = (Get-NetTCPConnection -LocalPort 5050 -State Listen -ErrorAction SilentlyContinue).OwningProcess | Select-Object -Unique; foreach ($p in $pids) { if ($p -and $p -gt 0) { Stop-Process -Id $p -Force -ErrorAction SilentlyContinue } }; if ($pids) { Start-Sleep 1 }"
rem Start Ollama's server if it isn't already listening
powershell -NoProfile -Command "if (-not (Test-NetConnection 127.0.0.1 -Port 11434 -InformationLevel Quiet -WarningAction SilentlyContinue)) { Start-Process ollama -ArgumentList 'serve' -WindowStyle Minimized; Start-Sleep 4 }"
echo Starting ORION AI on http://127.0.0.1:5050 ...
start "" cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:5050"
venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 5050
pause
