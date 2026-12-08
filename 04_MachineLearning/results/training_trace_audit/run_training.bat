@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"

set "EXP=%~1"
if "%EXP%"=="" set "EXP=experiment_002"

echo ============================================================
echo  Tiny MLP audit - full re-run (baseline + record + verify)
echo  Experiment: %EXP%
echo  First run will download the ML stack (torch etc.) if missing.
echo ============================================================

call :set_python
if not defined PY (
    echo [ERROR] Python not found.
    echo Put 03_Python_Runtime next to this folder, or install Python 3.14 x64.
    pause
    exit /b 1
)

%PY% -c "import numpy,pandas,matplotlib,sklearn,torch,h5py" >nul 2>nul
if errorlevel 1 (
    echo Missing ML packages. Calling project setup_pip.ps1 -Mode ML -Yes ...
    call :call_setup ML
    call :set_python
    %PY% -c "import h5py" >nul 2>nul
    if errorlevel 1 (
        echo Installing h5py ...
        %PY% -m pip install h5py==3.16.0 --no-cache-dir
    )
)

%PY% -c "import numpy,pandas,matplotlib,sklearn,torch,h5py" >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Dependencies still missing.
    echo Try: %PY% -m pip install -r requirements-audit-lock.txt
    pause
    exit /b 1
)

echo.
echo Running full audit. This can take about 10-15 minutes on CPU ...
%PY% scripts\training_audit.py full --experiment %EXP% --overwrite --no-zip
if errorlevel 1 (
    echo [ERROR] Training/audit failed.
    pause
    exit /b 1
)

if exist "records\%EXP%" (
    %PY% scripts\make_html_report.py records\%EXP% OPEN_REPORT_%EXP%.html
    if exist "OPEN_REPORT_%EXP%.html" start "" "OPEN_REPORT_%EXP%.html"
)

echo.
echo Done. New experiment: records\%EXP%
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