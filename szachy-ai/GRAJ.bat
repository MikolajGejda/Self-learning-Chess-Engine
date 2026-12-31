@echo off
cd /d "%~dp0"
if not exist run\model.pt (
    echo Najpierw uruchom START.bat i poczekaj na linijke "iteracja 1".
    pause
    exit /b
)
.venv\Scripts\python.exe play.py
pause
