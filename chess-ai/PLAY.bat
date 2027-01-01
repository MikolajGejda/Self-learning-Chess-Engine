@echo off
cd /d "%~dp0"
if not exist run\model.pt (
    echo First run START.bat and wait for the line "iteration 1".
    pause
    exit /b
)
.venv\Scripts\python.exe play.py
pause
