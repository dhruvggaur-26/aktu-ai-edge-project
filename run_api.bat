@echo off
cd /d "%~dp0"
echo ===================================================
echo Starting SentiEdge AI — FastAPI REST Service
echo ===================================================
if exist .venv\Scripts\activate.bat (
    call .venv\Scripts\activate.bat
    python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
) else (
    echo [.venv] not found. Running with system python...
    uvicorn src.api.main:app --host 127.0.0.1 --port 8000
)
pause
