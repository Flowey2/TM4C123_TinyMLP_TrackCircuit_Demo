@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo =============================================
echo   TM4C123 Tiny MLP - Python environment setup
echo =============================================
echo.
echo This is only needed if 03_Python_Runtime is absent.
echo It creates .venv and installs requirements.txt.
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python not found in PATH. Install Python 3.14 x64 first.
    pause
    exit /b 1
)

python -m venv .venv
if errorlevel 1 (
    echo [ERROR] Failed to create .venv
    pause
    exit /b 1
)

.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Dependency installation failed.
    pause
    exit /b 1
)

echo.
echo [OK] Environment ready.
echo Run: .venv\Scripts\python.exe run_all.py
pause