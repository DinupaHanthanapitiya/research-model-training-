@echo off
cd /d "%~dp0"

set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" (
	echo [ERROR] Virtual environment not found at .venv\Scripts\python.exe
	echo Create it first, then install dependencies from requirements.txt
	pause
	exit /b 1
)

"%PYTHON_EXE%" -m uvicorn backend.main:app --host 0.0.0.0 --port 8001
pause
