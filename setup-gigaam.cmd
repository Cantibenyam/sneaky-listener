@echo off
setlocal
chcp 65001 >nul
if not exist "%~dp0.venv\Scripts\python.exe" (
  echo Run setup.cmd --small-only first. GigaAM does not replace the Whisper/Qwen environment.
  exit /b 1
)
set "PYTHONIOENCODING=utf-8"
set "TEMP=%~dp0cache\tmp"
set "TMP=%~dp0cache\tmp"
"%~dp0.venv\Scripts\python.exe" "%~dp0provision_gigaam.py" %*
exit /b %errorlevel%
