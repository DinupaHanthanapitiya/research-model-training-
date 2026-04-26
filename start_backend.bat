@echo off
cd /d "%~dp0"

set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"

echo ====================================================
echo  Smart Contract Vulnerability Detection - Backend
echo  Model : models\solidity_model_colab\best_model.pt
echo  Port  : 8001
echo ====================================================

if not exist "%PYTHON_EXE%" (
    echo [ERROR] Virtual environment not found at .venv\Scripts\python.exe
    echo Please create it and install dependencies:
    echo   python -m venv .venv
    echo   .venv\Scripts\pip install -r requirements.txt
    pause
    exit /b 1
)

echo [OK] Virtual environment found.

echo.
if exist "dataset\balanced_dataset.csv" (
    echo [OK] Balanced dataset: dataset\balanced_dataset.csv
) else if exist "backend\dataset\balanced_dataset.csv" (
    echo [OK] Balanced dataset: backend\dataset\balanced_dataset.csv
) else (
    echo [WARN] Balanced dataset not found.
    echo        It will be created during upload/balance flow.
)

echo.
echo [..] Verifying model checkpoint...

if not exist "models\solidity_model_colab\best_model.pt" (
    echo [WARN] Primary model not found at models\solidity_model_colab\best_model.pt
) else (
    echo [OK] Model checkpoint: models\solidity_model_colab\best_model.pt
)

echo.
echo Starting FastAPI server on http://0.0.0.0:8001 ...
echo.
"%PYTHON_EXE%" -m uvicorn backend.main:app --reload --host 0.0.0.0 --port 8001
pause
