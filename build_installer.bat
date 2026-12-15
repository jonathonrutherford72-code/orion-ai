@echo off
title Build ORION AI Installer (install.exe)
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0installer\build_installer.ps1"
if errorlevel 1 (
  echo Build failed!
  pause
  exit /b 1
)
echo.
echo Installer ready at: %~dp0dist\install.exe
pause
