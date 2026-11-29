@echo off
setlocal
title RAG-Fusion Studio - Test Suite
cd /d "%~dp0"

REM ---- Activate virtual environment if present, else use global Python ----
if exist "venv\Scripts\activate.bat" (
    call "venv\Scripts\activate.bat"
    echo [INFO] Activated virtual environment: venv
) else (
    echo [INFO] No venv found - using global Python.
)

echo.
echo ============================================================
echo    Running the RAG-Fusion test suite...
echo ============================================================
echo.

python test_api.py

echo.
echo ============================================================
echo    Test run finished.
echo ============================================================
pause
