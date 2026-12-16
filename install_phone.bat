@echo off
powershell -ExecutionPolicy Bypass -File "%~dp0install_phone.ps1" %*
if %ERRORLEVEL% NEQ 0 (
    echo.
    pause
)
