@echo off
cd /d "%~dp0"
title Elo bota
.venv\Scripts\python.exe rating.py
.venv\Scripts\python.exe rating.py --tactics
echo.
echo Historia pomiarow: run\elo.csv
pause
