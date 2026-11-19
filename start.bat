@echo off
REM =====================================================================
REM  Local Pro Real Estate 3D Digital Twin Engine - Windows launcher
REM  Usage:  start.bat [photos-folder]   (default: projects\sample_apartment\photos)
REM =====================================================================
setlocal
cd /d "%~dp0"

set "INPUT=%~1"
if "%INPUT%"=="" set "INPUT=projects\sample_apartment\photos"

REM Prefer the provisioned .venv if it exists, else system python.
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"

%PY% --version >nul 2>&1
if errorlevel 1 (
    echo [start] Python not found. Install Python 3.10+ or run: uv python install 3.10
    exit /b 1
)

REM One-time environment provisioning (idempotent).
if not exist ".venv" (
    echo [start] First run detected - provisioning environment ^& weights...
    %PY% scripts\setup_env.py
)

%PY% run.py --input "%INPUT%" --launch
endlocal
