@echo off
setlocal
title RAG-Fusion Studio - Demo Server
cd /d "%~dp0"

if exist "venv\Scripts\activate.bat" (
    call "venv\Scripts\activate.bat"
    echo [INFO] Activated virtual environment: venv
) else (
    echo [INFO] No venv found - using global Python.
)

where python >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python was not found in PATH.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo    RAG-Fusion Studio
echo    Web GUI :  http://127.0.0.1:8050/ui
echo    API Docs:  http://127.0.0.1:8050/docs
echo ============================================================
echo.

netstat -ano | findstr ":8050" | findstr "LISTENING" >nul 2>&1
if %errorlevel%==0 goto warn_port
goto launch_server

:warn_port
echo [WARNING] Port 8050 is already in use by another process:
netstat -ano | findstr ":8050" | findstr "LISTENING"
echo Close that process or change --port 8050 to 8051.
echo.

:launch_server
start /min cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:8050/ui"
python -m uvicorn main:app --host 127.0.0.1 --port 8050

echo.
echo [INFO] Server stopped.
pause