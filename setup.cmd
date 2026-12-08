@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONIOENCODING=utf-8"
set "TEMP=%~dp0cache\tmp"
set "TMP=%TEMP%"
if not exist "%TEMP%" mkdir "%TEMP%"
py -3.10 bootstrap.py
if errorlevel 1 exit /b 1
"%~dp0.venv\Scripts\python.exe" provision.py
if errorlevel 1 exit /b 1
if /i "%~1"=="--small-only" exit /b 0
call "%~dp0setup-gpu.cmd"
exit /b %errorlevel%
