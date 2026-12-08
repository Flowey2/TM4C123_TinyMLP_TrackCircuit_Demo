@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"

echo ============================================================
echo  Tiny MLP audit - check records / refresh 14 figures / open report
echo  No manual Python environment setup required.
echo ============================================================

call :set_python
if not defined PY (
    echo [ERROR] Python not found.
    echo Put 03_Python_Runtime next to this folder, or install Python 3.14 x64.
    pause
    exit /b 1
)

echo [1/4] Checking basic packages ...
%PY% -c "import numpy,pandas,matplotlib,sklearn" >nul 2>nul
if errorlevel 1 (
    echo     Missing numpy/pandas/matplotlib/sklearn.
    echo     Calling project setup_pip.ps1 -Mode ML -Yes ...
    call :call_setup ML
    call :set_python
)

echo [2/4] Checking h5py ...
%PY% -c "import h5py" >nul 2>nul
if errorlevel 1 (
    echo     h5py missing. Bootstrapping pip in Dashboard mode and installing h5py ...
    call :call_setup Dashboard
    call :set_python
    %PY% -m pip install h5py==3.16.0 --no-cache-dir
)

%PY% -c "import numpy,pandas,matplotlib,sklearn,h5py" >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Dependencies still missing.
    echo Try: %PY% -m pip install -r requirements-audit-lock.txt
    pause
    exit /b 1
)

echo [3/4] Checking HDF5 records ...
%PY% scripts\check_audit_env.py --check-trace
if errorlevel 1 (
    echo [ERROR] HDF5 check failed.
    pause
    exit /b 1
)

echo [4/4] Regenerating 14 figures and static HTML ...
set "FULLTRACE=0"
if exist "records\experiment_001\trace\epoch_0066.h5" set "FULLTRACE=1"
if "%FULLTRACE%"=="1" (
    %PY% scripts\training_visualizer.py records\experiment_001
    if errorlevel 1 echo [WARN] Figure regeneration failed; existing figures will be used.
) else (
    echo [WARN] Full 66 trace not downloaded. Keeping existing 14 figures unchanged.
)
%PY% scripts\make_html_report.py records\experiment_001

if exist "OPEN_REPORT.html" start "" "OPEN_REPORT.html"
echo.
echo Done.
pause
exit /b 0

:set_python
set "PY="
if exist "..\03_Python_Runtime\python.exe" set "PATH=%CD%\..\03_Python_Runtime;%PATH%"
if exist "03_Python_Runtime\python.exe" set "PATH=%CD%\03_Python_Runtime;%PATH%"
where python >nul 2>nul && set "PY=python"
if not defined PY (
    where py >nul 2>nul && set "PY=py -3"
)
exit /b 0

:call_setup
set "SETUP="
if exist "..\setup_pip.ps1" set "SETUP=..\setup_pip.ps1"
if not defined SETUP if exist "setup_pip.ps1" set "SETUP=setup_pip.ps1"
if not defined SETUP (
    echo     [WARN] setup_pip.ps1 not found. Try manual pip install.
    exit /b 0
)
powershell -NoProfile -ExecutionPolicy Bypass -File "%SETUP%" -Mode %~1 -Yes
exit /b 0