@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONIOENCODING=utf-8"
set "TEMP=%~dp0cache\tmp"
set "TMP=%TEMP%"
if not exist "%TEMP%" mkdir "%TEMP%"
if not exist "%~dp0.venv\Scripts\python.exe" (
  echo Run setup.cmd --small-only first. No global CUDA installation is needed.
  exit /b 1
)
"%~dp0.venv\Scripts\python.exe" provision_gpu.py %*
exit /b %errorlevel%
