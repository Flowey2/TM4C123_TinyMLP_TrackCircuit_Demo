@echo off
chcp 65001 >nul
cd /d "%~dp0"
if exist "OPEN_REPORT.html" (
    start "" "OPEN_REPORT.html"
) else (
    echo [ERROR] OPEN_REPORT.html not found.
    pause
    exit /b 1
)