@echo off
chcp 65001 >nul
cd /d "%~dp0"

set "PY=03_Python_Runtime\python.exe"
if not exist "%PY%" if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"

echo =============================================
echo    TM4C123 Tiny MLP Track Circuit Demo
echo =============================================
echo.
echo COM10 @ 115200
echo http://127.0.0.1:8000/
echo.
"%PY%" 02_Python_Monitor\run_dashboard.py
echo.
echo Program exited.
pause