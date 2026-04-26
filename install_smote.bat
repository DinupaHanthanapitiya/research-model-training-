@echo off
cd /d "%~dp0"

set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"

echo ====================================================
echo  Installing SMOTE Support
echo ====================================================

if not exist "%PYTHON_EXE%" (
    echo [ERROR] Virtual environment not found at .venv\Scripts\python.exe
    echo Please create it first:
    echo   python -m venv .venv
    pause
    exit /b 1
)

echo [..] Installing imbalanced-learn...
"%PYTHON_EXE%" -m pip install imbalanced-learn

echo.
echo [OK] SMOTE dependency installation complete.
pause
