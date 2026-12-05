
@echo off
title CropGuard AI - Startup

cd /d "%~dp0"

echo Starting CropGuard AI...

if not exist "node_modules" (
    echo Installing frontend dependencies...
    call npm install
)

set "PYTHON_CMD="
if exist ".venv\Scripts\python.exe" (
    set "PYTHON_CMD=.venv\Scripts\python.exe"
) else (
    py -3.11 -c "import importlib.util, sys; sys.exit(0 if all(importlib.util.find_spec(m) for m in ('fastapi','uvicorn','tensorflow','PIL','numpy')) else 1)" >nul 2>&1
    if not errorlevel 1 (
        set "PYTHON_CMD=py -3.11"
    ) else (
        python -c "import importlib.util, sys; sys.exit(0 if all(importlib.util.find_spec(m) for m in ('fastapi','uvicorn','tensorflow','PIL','numpy')) else 1)" >nul 2>&1
        if not errorlevel 1 (
            set "PYTHON_CMD=python"
        )
    )
)

if "%PYTHON_CMD%"=="" (
    echo Setting up Python virtual environment ^(.venv^)...
    py -3.11 -m venv .venv >nul 2>&1
    if errorlevel 1 (
        py -3 -m venv .venv >nul 2>&1
        if errorlevel 1 (
            python -m venv .venv
        )
    )
    if not exist ".venv\Scripts\python.exe" (
        echo ERROR: Python 3.10/3.11 was not found. Please install Python 3.11 and run again.
        pause
        exit /b 1
    )
    set "PYTHON_CMD=.venv\Scripts\python.exe"
    echo Installing AI backend dependencies...
    call ".venv\Scripts\python.exe" -m pip install --upgrade pip
    call ".venv\Scripts\python.exe" -m pip install -r backend\requirements.txt
)

netstat -ano | findstr ":8000 " | findstr "LISTENING" >nul
if errorlevel 1 (
    echo Starting AI Backend on port 8000...
    start "CropGuard AI Backend" cmd /k "cd /d "%~dp0" && %PYTHON_CMD% -m uvicorn backend.main:app --host 127.0.0.1 --port 8000"
) else (
    echo AI Backend is already running on port 8000.
)

netstat -ano | findstr ":5173 " | findstr "LISTENING" >nul
if errorlevel 1 (
    echo Starting Frontend on port 5173...
    start "CropGuard AI Frontend" cmd /k "cd /d "%~dp0" && npm run dev"
) else (
    echo Frontend is already running on port 5173.
)

echo Waiting for AI backend to load models (this takes ~10-15s)...
set /a WAIT_TRIES=0
:wait_backend
curl.exe -sf http://127.0.0.1:8000/health >nul 2>&1
if not errorlevel 1 goto backend_ready
set /a WAIT_TRIES+=1
if %WAIT_TRIES% GEQ 45 goto backend_ready
timeout /t 1 /nobreak >nul
goto wait_backend

:backend_ready
start http://localhost:5173/

exit
