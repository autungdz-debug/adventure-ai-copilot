@echo off
powershell -ExecutionPolicy Bypass -File "%~dp0build_all_apks.ps1"
if %ERRORLEVEL% NEQ 0 (
    echo.
    pause
)
