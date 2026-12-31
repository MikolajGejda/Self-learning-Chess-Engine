@echo off
cd /d "%~dp0"
title Nauka z Lichess
if not exist .venv\Scripts\python.exe (
    echo Najpierw uruchom START.bat.
    goto end
)
echo WAZNE: zamknij okno treningu "Szachy AI", zanim bedziesz kontynuowac.
pause
.venv\Scripts\python.exe -m pip install zstandard
.venv\Scripts\python.exe pretrain.py
:end
pause
