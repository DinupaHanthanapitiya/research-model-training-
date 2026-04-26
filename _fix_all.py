"""
ALL-IN-ONE FIX:
1. Removes the stale orphan block from backend/main.py (fixes IndentationError)
2. Writes all bat files with correct Windows CRLF line endings

Run from project root:
    .venv\Scripts\python.exe _fix_all.py
"""
import py_compile, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ============================================================
# PART 1: Fix backend/main.py
# ============================================================
print("=" * 60)
print("PART 1: Fixing backend/main.py")
print("=" * 60)

main_py = ROOT / "backend" / "main.py"
lines = main_py.read_text(encoding="utf-8").splitlines(keepends=True)
print(f"  Lines before: {len(lines)}")

# Find first History marker
h1 = next((i for i, l in enumerate(lines) if "# ============== History ==============" in l), None)
# Find the real 'async def get_history' after h1
real = next((i for i, l in enumerate(lines) if i > (h1 or 0) and "async def get_history" in l), None)

assert h1 is not None, "Cannot find History marker"
assert real is not None, "Cannot find async def get_history"

# Walk back from real to find its @app.get decorator
dec = real - 1
while dec > h1 and not lines[dec].strip().startswith("@app.get"):
    dec -= 1
keep_from = dec if lines[dec].strip().startswith("@app.get") else real

print(f"  First History marker : line {h1 + 1}")
print(f"  Stale block ends at  : line {keep_from} (resume from here)")

cleaned = lines[:h1 + 1] + ["\n"] + lines[keep_from:]
main_py.write_text("".join(cleaned), encoding="utf-8")
print(f"  Lines after : {len(cleaned)}")

try:
    py_compile.compile(str(main_py), doraise=True)
    print("  [OK] main.py syntax clean")
except py_compile.PyCompileError as e:
    print(f"  [FAIL] {e}")
    sys.exit(1)

# ============================================================
# PART 2: Write bat files with CRLF
# ============================================================
print()
print("=" * 60)
print("PART 2: Writing bat files (CRLF)")
print("=" * 60)

def bat(name, content):
    crlf = content.replace("\r\n", "\n").replace("\n", "\r\n")
    (ROOT / name).write_bytes(crlf.encode("ascii", errors="replace"))
    print(f"  [OK] {name}")

bat("start_backend.bat", """\
@echo off
cd /d "%~dp0"
echo [Backend] Starting on http://localhost:8001 ...
.venv\\Scripts\\python.exe -m uvicorn backend.main:app --reload --host 0.0.0.0 --port 8001
pause
""")

bat("start_frontend.bat", """\
@echo off
cd /d "%~dp0frontend"
set PORT=3002
set REACT_APP_API_URL=http://localhost:8001
echo [Frontend] Starting on http://localhost:3002 ...
npm start
pause
""")

bat("start_all.bat", """\
@echo off
cd /d "%~dp0"
echo Launching Backend on port 8001 ...
start "Backend" /D "%~dp0" cmd /k ".venv\\Scripts\\python.exe -m uvicorn backend.main:app --reload --host 0.0.0.0 --port 8001"
timeout /t 4 /nobreak > nul
echo Launching Frontend on port 3002 ...
start "Frontend" /D "%~dp0frontend" cmd /k "set PORT=3002 && set REACT_APP_API_URL=http://localhost:8001 && npm start"
echo.
echo Backend  : http://localhost:8001
echo Frontend : http://localhost:3002
echo Docs     : http://localhost:8001/docs
pause
""")

bat("install_smote.bat", """\
@echo off
cd /d "%~dp0"
echo Installing imbalanced-learn ...
.venv\\Scripts\\python.exe -m pip install --upgrade pip
.venv\\Scripts\\python.exe -m pip install imbalanced-learn
echo Done.
pause
""")

bat("clean_models.bat", """\
@echo off
cd /d "%~dp0"
echo Cleaning legacy model files ...
if exist "models\\assbert_vulnerability.disabled.pt" del /f /q "models\\assbert_vulnerability.disabled.pt"
if exist "models\\integrated_al_ssl_model.pt"        del /f /q "models\\integrated_al_ssl_model.pt"
if exist "models\\backups"                           rmdir /s /q "models\\backups"
echo.
if exist "models\\solidity_model_colab\\best_model.pt" (echo [OK] Primary model present) else (echo [MISSING] models\\solidity_model_colab\\best_model.pt)
if exist "dataset\\balanced_dataset.csv"              (echo [OK] Balanced dataset present) else (echo [WARN] balanced_dataset.csv not found)
echo Cleanup done.
pause
""")

# ============================================================
print()
print("=" * 60)
print("ALL DONE")
print("  main.py  : syntax clean")
print("  bat files: written with CRLF")
print()
print("Next steps:")
print("  1. Double-click start_backend.bat")
print("  2. Double-click start_frontend.bat")
print("=" * 60)
