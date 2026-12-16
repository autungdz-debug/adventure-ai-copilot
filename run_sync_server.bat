@echo off
chcp 65001 >nul
cd /d "%~dp0"
"C:\Users\Admin\AppData\Local\Programs\Python\Python311\python.exe" "src\sync_server.py"
pause
