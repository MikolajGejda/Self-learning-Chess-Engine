@echo off
cd /d "%~dp0"
title Bot test
echo Network only (measures training progress):
.venv\Scripts\python.exe play.py --test 10 --sims 100
echo.
echo Network with the tactical check (this is how it plays against you):
.venv\Scripts\python.exe play.py --test 10 --sims 100 --tactics
pause
