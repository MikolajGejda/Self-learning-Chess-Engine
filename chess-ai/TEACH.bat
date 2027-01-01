@echo off
cd /d "%~dp0"
title Lessons with Stockfish
.venv\Scripts\python.exe teach.py
echo.
echo If there is an error above, take a screenshot and send it in the chat.
pause
