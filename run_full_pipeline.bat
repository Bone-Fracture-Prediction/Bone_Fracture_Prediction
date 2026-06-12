@echo off
cd /d "%~dp0"
echo ============================================================
echo  BONE FRACTURE DETECTION - FULL TRAINING PIPELINE
echo ============================================================

if exist ".venv310\Scripts\activate.bat" (
    call .venv310\Scripts\activate.bat
) else (
    echo WARNING: .venv310 not found, using system python
)

set PYTHON=python
if exist ".venv310\Scripts\python.exe" set PYTHON=.venv310\Scripts\python.exe

echo.
echo [1/6] Installing requirements...
%PYTHON% -m pip install -r requirements.txt
if errorlevel 1 goto :failed

echo.
echo [2/6] Balancing dataset...
%PYTHON% data_balancer.py
if errorlevel 1 goto :failed

echo.
echo [3/6] Verifying training labels...
%PYTHON% verify_training_labels.py
if errorlevel 1 goto :failed

echo.
echo [4/6] Training body-parts router (fixes Arm-Leg routing)...
%PYTHON% training_parts.py
if errorlevel 1 goto :failed

echo.
echo [5/6] Training fracture specialists...
%PYTHON% training_fracture.py
if errorlevel 1 goto :failed

echo.
echo [6/6] Final validation...
%PYTHON% final_validation.py

echo.
echo ============================================================
echo  PIPELINE COMPLETE - run: %PYTHON% mainGUI.py
echo ============================================================
pause
exit /b 0

:failed
echo.
echo PIPELINE FAILED - see errors above.
pause
exit /b 1
