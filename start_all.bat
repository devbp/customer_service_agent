@echo off
rem Starts the auth API, the customer chat app and the admin app, each in its own window.
rem Double-click it, or run start_all.bat. To stop an app, close its window (or press Ctrl+C in it).
rem An app whose port is already in use is left as it is.
setlocal
cd /d "%~dp0"

set API_PORT=8000
set CHAT_PORT=8501
set ADMIN_PORT=8502

if not exist ".env" (
    echo .env is missing. Create it first; see "Configure .env" in README.md.
    pause
    exit /b 1
)
python -m uv --version >nul 2>&1
if errorlevel 1 (
    echo Python or uv was not found. Install uv with: python -m pip install uv
    pause
    exit /b 1
)

rem --- 1. Auth API: both apps sign in through it, so wait until it answers ---
call :in_use %API_PORT%
if not errorlevel 1 (
    echo Port %API_PORT% is already in use: not starting the auth API.
) else (
    echo Starting the auth API on port %API_PORT%...
    start "Auth API" cmd /k python -m uv run uvicorn customer_support_agent.auth_api:app --port %API_PORT%
)

set /a TRIES=0
:wait_api
curl -s -f -o nul --max-time 3 http://127.0.0.1:%API_PORT%/health
if not errorlevel 1 goto api_ready
set /a TRIES+=1
if %TRIES% geq 30 (
    echo The auth API did not answer. Check the "Auth API" window for the error.
    pause
    exit /b 1
)
ping -n 2 127.0.0.1 >nul
goto wait_api
:api_ready
echo The auth API is ready.

rem --- 2. Customer chat app ---
call :in_use %CHAT_PORT%
if not errorlevel 1 (
    echo Port %CHAT_PORT% is already in use: not starting the chat app.
) else (
    echo Starting the chat app on port %CHAT_PORT%...
    start "Support chat" cmd /k python -m uv run streamlit run src/customer_support_agent/customer_support_gui.py --server.port %CHAT_PORT%
)

rem --- 3. Admin app ---
call :in_use %ADMIN_PORT%
if not errorlevel 1 (
    echo Port %ADMIN_PORT% is already in use: not starting the admin app.
) else (
    echo Starting the admin app on port %ADMIN_PORT%...
    start "Support admin" cmd /k python -m uv run streamlit run src/customer_support_agent/admin_gui.py --server.port %ADMIN_PORT%
)

echo.
echo Auth API:     http://localhost:%API_PORT%/docs
echo Support chat: http://localhost:%CHAT_PORT%
echo Admin:        http://localhost:%ADMIN_PORT%
echo.
echo The apps open in your browser when they are ready.
exit /b 0

rem Exit code 0 if something answers on the port, 1 if not.
:in_use
curl -s -o nul --max-time 3 http://127.0.0.1:%1/
if errorlevel 1 exit /b 1
exit /b 0
