@echo off
cd /d "%~dp0"
title Chess AI

if not exist .venv\Scripts\python.exe (
    echo Creating the environment...
    py -3.12 -m venv .venv
)
if not exist .venv\Scripts\python.exe goto nopython
set PY=.venv\Scripts\python.exe

if exist .venv\ready.txt goto train
echo Installing libraries. This may take 10-20 minutes...
where nvidia-smi >nul 2>&1
if errorlevel 1 goto cpu

%PY% -m pip install torch --index-url https://download.pytorch.org/whl/cu128
%PY% -c "import torch; (torch.ones(2,device='cuda')*2).sum().item()"
if not errorlevel 1 goto cpu
%PY% -m pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu126

:cpu
%PY% -m pip install -r requirements.txt
if errorlevel 1 goto fail

echo Quick test...
%PY% train.py --dir test --games 4 --sims 8 --positions 200 --steps 10 --max-plies 60 --iterations 1
if errorlevel 1 goto fail
echo ok> .venv\ready.txt

:train
echo.
echo TRAINING. Stop: Ctrl+C. Running START.bat again resumes the work.
echo.
%PY% -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"
if errorlevel 1 goto slow
%PY% train.py --adjudicate
goto end

:slow
echo No supported NVIDIA card - using CPU-only settings.
%PY% train.py --adjudicate --games 16 --sims 100 --positions 1000
goto end

:nopython
echo Python 3.12 not found. Type in the command prompt: winget install Python.Python.3.12
goto end

:fail
echo.
echo SOMETHING WENT WRONG. Take a screenshot of this window and send it in the chat.

:end
pause
