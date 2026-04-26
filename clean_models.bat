@echo off
cd /d "%~dp0"

echo ====================================================
echo  Model Directory Cleanup
echo  Removes legacy/unused model checkpoints.
echo  Keeps: models\solidity_model_colab\best_model.pt
echo         backend\solidity_model (1)\best_model.pt
echo ====================================================

REM ─── Remove legacy disabled model (old name) ──────────────────
echo.
echo [..] Checking for assbert_vulnerability.disabled.pt ...
if exist "models\assbert_vulnerability.disabled.pt" (
    del /f /q "models\assbert_vulnerability.disabled.pt"
    echo [OK] Deleted: models\assbert_vulnerability.disabled.pt
) else (
    echo  --  Not found (already clean).
)

REM ─── Remove old integrated AL/SSL checkpoint ──────────────────
echo.
echo [..] Checking for integrated_al_ssl_model.pt ...
if exist "models\integrated_al_ssl_model.pt" (
    del /f /q "models\integrated_al_ssl_model.pt"
    echo [OK] Deleted: models\integrated_al_ssl_model.pt
) else (
    echo  --  Not found (already clean).
)

REM ─── Remove models\backups directory ──────────────────────────
echo.
echo [..] Checking for models\backups directory ...
if exist "models\backups" (
    rmdir /s /q "models\backups"
    echo [OK] Deleted: models\backups\ (and all contents)
) else (
    echo  --  Not found (already clean).
)

REM ─── Remove any stray .pt files NOT in the two known dirs ──────
echo.
echo [..] Checking for stray *.pt files in models\ root ...
set "STRAY_FOUND=0"
for %%F in ("models\*.pt") do (
    echo [WARN] Stray checkpoint found: %%F - deleting ...
    del /f /q "%%F"
    set "STRAY_FOUND=1"
)
if "%STRAY_FOUND%"=="0" (
    echo  --  No stray .pt files found in models\ root.
)

REM ─── Verify surviving checkpoints ─────────────────────────────
echo.
echo ====================================================
echo  Verification - Active Model Checkpoints
echo ====================================================
if exist "models\solidity_model_colab\best_model.pt" (
    echo  [OK] models\solidity_model_colab\best_model.pt
) else (
    echo  [!!] MISSING: models\solidity_model_colab\best_model.pt
    echo       This is the PRIMARY model used by the backend!
)

if exist "backend\solidity_model (1)\best_model.pt" (
    echo  [OK] backend\solidity_model (1)\best_model.pt
) else (
    echo  [!!] MISSING: backend\solidity_model (1)\best_model.pt
    echo       This is used by model_evaluation_matrix.py
)

echo.
echo ====================================================
echo  Balanced Dataset Files
echo ====================================================
if exist "dataset\balanced_dataset.csv" (
    echo  [OK] dataset\balanced_dataset.csv
) else (
    echo  [WARN] dataset\balanced_dataset.csv not found.
)

if exist "backend\dataset\balanced_dataset.csv" (
    echo  [OK] backend\dataset\balanced_dataset.csv
) else (
    echo  [WARN] backend\dataset\balanced_dataset.csv not found.
)

echo.
echo ====================================================
echo  Cleanup complete.
echo  The system is configured for 5-class detection:
echo    0 - Dangerous Delegatecall
echo    1 - Integer Overflow
echo    2 - Reentrancy
echo    3 - Timestamp Dependency
echo    4 - Safe
echo ====================================================
pause
