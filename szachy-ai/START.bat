@echo off
cd /d "%~dp0"
title Szachy AI

if not exist .venv\Scripts\python.exe (
    echo Tworze srodowisko...
    py -3.12 -m venv .venv
)
if not exist .venv\Scripts\python.exe goto nopython
set PY=.venv\Scripts\python.exe

if exist .venv\gotowe.txt goto train
echo Instaluje biblioteki. To moze potrwac kilkanascie minut...
where nvidia-smi >nul 2>&1
if errorlevel 1 goto cpu

%PY% -m pip install torch --index-url https://download.pytorch.org/whl/cu128
%PY% -c "import torch; (torch.ones(2,device='cuda')*2).sum().item()"
if not errorlevel 1 goto cpu
%PY% -m pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu126

:cpu
%PY% -m pip install -r requirements.txt
if errorlevel 1 goto fail

echo Szybki test...
%PY% train.py --dir test --games 4 --sims 8 --positions 200 --steps 10 --max-plies 60 --iterations 1
if errorlevel 1 goto fail
echo ok> .venv\gotowe.txt

:train
echo.
echo TRENING. Zatrzymanie: Ctrl+C. Ponowne uruchomienie START.bat wznawia prace.
echo.
%PY% -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"
if errorlevel 1 goto slow
%PY% train.py --adjudicate
goto end

:slow
echo Brak obslugiwanej karty NVIDIA - ustawienia dla samego procesora.
%PY% train.py --adjudicate --games 16 --sims 100 --positions 1000
goto end

:nopython
echo Nie znaleziono Pythona 3.12. Wpisz w wierszu polecen: winget install Python.Python.3.12
goto end

:fail
echo.
echo COS POSZLO NIE TAK. Zrob zrzut ekranu tego okna i wyslij go na czacie.

:end
pause
