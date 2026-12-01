@echo off
cd /d "%~dp0"
echo ===================================================
echo Starting SentiEdge AI — Enterprise Analytics Dashboard
echo ===================================================
if exist .venv\Scripts\activate.bat (
    call .venv\Scripts\activate.bat
    python -m streamlit run src\dashboard\app.py --server.address 127.0.0.1 --server.port 8501
) else (
    echo [.venv] not found. Running with system python...
    streamlit run src\dashboard\app.py --server.address 127.0.0.1 --server.port 8501
)
pause
