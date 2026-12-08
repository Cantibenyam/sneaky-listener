@echo off
setlocal
chcp 65001 >nul
if not exist "%~dp0.venv\Scripts\python.exe" (
  echo Run setup.cmd once first. Inference will never download missing files.
  exit /b 1
)
set "PYTHONIOENCODING=utf-8"
"%~dp0.venv\Scripts\python.exe" "%~dp0meeting_notes.py" %*
set "NOTES_EXIT=%errorlevel%"
rem Keep a no-argument / double-click session open so results remain visible.
if "%~1"=="" pause
exit /b %NOTES_EXIT%
