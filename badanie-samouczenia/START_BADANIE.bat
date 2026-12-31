@echo off
cd /d "%~dp0"
title Badanie samouczenia
set PY=.venv\Scripts\python.exe

if not exist %PY% (
    echo Tworze srodowisko...
    py -3.12 -m venv .venv
)
if not exist %PY% goto nopython
if exist .venv\gotowe.txt goto start

echo Instaluje biblioteki. To moze potrwac kilkanascie minut...
%PY% -m pip install -r requirements.txt
if errorlevel 1 goto fail
echo Sprawdzam program...
%PY% test_badanie.py
if errorlevel 1 goto fail
echo ok> .venv\gotowe.txt

:start
echo.
echo NAUKA. Zatrzymanie: Ctrl+C. Ponowne uruchomienie START_BADANIE.bat wznawia prace.
echo.
%PY% prowadz.py
if errorlevel 1 goto fail
goto end

:nopython
echo Nie znaleziono Pythona 3.12. Wpisz w wierszu polecen: winget install Python.Python.3.12
goto end

:fail
echo.
echo COS POSZLO NIE TAK. Napisz o tym na czacie. Szczegoly sa w folderze wyniki.

:end
pause
