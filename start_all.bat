@echo off
cd /d "%~dp0"

set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"

echo ====================================================
echo  Smart Contract Vulnerability Detection System
echo  5-Class Solidity Vulnerability Detector
echo  Backend  : http://localhost:8001
echo  Frontend : http://localhost:3002
echo ====================================================

if not exist "%PYTHON_EXE%" (
    echo.
    echo [ERROR] Virtual environment not found at .venv\Scripts\python.exe
    echo.
    echo Please set up the environment first:
    echo   python -m venv .venv
    echo   .venv\Scripts\pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)

echo.
echo [OK] Virtual environment found.
echo.

REM ── Check model checkpoint ──────────────────────────────────────
if not exist "models\solidity_model_colab\best_model.pt" (
    echo [WARN] Primary model not found: models\solidity_model_colab\best_model.pt
    echo        Backend will fall back to base CodeBERT weights.
) else (
    echo [OK] Model checkpoint : models\solidity_model_colab\best_model.pt
    echo [OK] Class names      : models\solidity_model_colab\class_names.json
)

REM ── Check balanced dataset ───────────────────────────────────────
echo.
if exist "dataset\balanced_dataset.csv" (
    echo [OK] Balanced dataset : dataset\balanced_dataset.csv
) else if exist "backend\dataset\balanced_dataset.csv" (
    echo [OK] Balanced dataset : backend\dataset\balanced_dataset.csv
) else (
    echo [WARN] Balanced dataset not found yet.
    echo        Uploading / balancing will generate it.
)

echo.
echo  Vulnerability Classes (5-class mapping):
echo    0 - Dangerous Delegatecall   [Critical]
echo    1 - Integer Overflow         [High]
echo    2 - Reentrancy               [Critical]
echo    3 - Timestamp Dependency     [Medium]
echo    4 - Safe                     [Safe]
echo.

REM ── Start FastAPI Backend ───────────────────────────────────────
echo [..] Launching FastAPI Backend on port 8001...
start "Backend - Vulnerability Detector" cmd.exe /k "cd /d ^"%~dp0^" && ^"%PYTHON_EXE%^" -m uvicorn backend.main:app --reload --host 0.0.0.0 --port 8001"

REM ── Small delay to allow backend to start before frontend ───────
timeout /t 3 /nobreak > nul

REM ── Start React Frontend ────────────────────────────────────────
echo [..] Launching React Admin Dashboard on port 3002...
start "Frontend - Admin Dashboard" cmd.exe /k "cd /d ^"%~dp0frontend^" && set PORT=3002 && set REACT_APP_API_URL=http://localhost:8001 && npm start"

echo.
echo ====================================================
echo  Both services are starting up!
echo  - Backend API  : http://localhost:8001
echo  - Frontend UI  : http://localhost:3002
echo  - API Docs     : http://localhost:8001/docs
echo  - Balanced CSV : dataset\balanced_dataset.csv
echo ====================================================
pause
