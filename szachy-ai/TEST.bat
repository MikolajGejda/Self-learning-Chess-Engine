@echo off
cd /d "%~dp0"
title Test bota
echo Sama siec (mierzy postep treningu):
.venv\Scripts\python.exe play.py --test 10 --sims 100
echo.
echo Siec z kontrola taktyczna (tak gra z Toba):
.venv\Scripts\python.exe play.py --test 10 --sims 100 --tactics
pause
