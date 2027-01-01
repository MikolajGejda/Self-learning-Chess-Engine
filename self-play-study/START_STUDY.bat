@echo off
cd /d "%~dp0"
title Self-play study
set PY=.venv\Scripts\python.exe

if not exist %PY% (
    echo Creating the environment...
    py -3.12 -m venv .venv
)
if not exist %PY% goto nopython
if exist .venv\ready.txt goto start

echo Installing libraries. This may take 10-20 minutes...
%PY% -m pip install -r requirements.txt
if errorlevel 1 goto fail
echo Checking the program...
%PY% test_study.py
if errorlevel 1 goto fail
echo ok> .venv\ready.txt

:start
echo.
echo TRAINING. Stop: Ctrl+C. Running START_STUDY.bat again resumes the work.
echo.
%PY% run_jobs.py
if errorlevel 1 goto fail
goto end

:nopython
echo Python 3.12 not found. Type in the command prompt: winget install Python.Python.3.12
goto end

:fail
echo.
echo SOMETHING WENT WRONG. Report it in the chat. Details are in the results folder.

:end
pause
