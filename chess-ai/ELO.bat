@echo off
cd /d "%~dp0"
title Bot Elo
.venv\Scripts\python.exe rating.py
.venv\Scripts\python.exe rating.py --tactics
echo.
echo Measurement history: run\elo.csv
pause
