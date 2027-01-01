@echo off
cd /d "%~dp0"
title Learning from Lichess
if not exist .venv\Scripts\python.exe (
    echo First run START.bat.
    goto end
)
echo IMPORTANT: close the "Chess AI" training window before you continue.
pause
.venv\Scripts\python.exe -m pip install zstandard
.venv\Scripts\python.exe pretrain.py
:end
pause
