# Szachy AI (uczenie przez grę z samym sobą, w stylu AlphaZero)

## Windows: najprościej
Dwukliknij `START.bat` (instaluje, testuje, trenuje). `GRAJ.bat` pozwala zagrać z modelem.
Laptop trzymaj pod zasilaniem i z otwartą klapą.

## Instalacja (Python 3.10+)
    python -m venv .venv
    .venv\Scripts\activate          (Windows)
    source .venv/bin/activate       (Mac/Linux)
    pip install -r requirements.txt

Karta NVIDIA: zainstaluj PyTorch z obsługą CUDA wg https://pytorch.org/get-started/locally/

## Szybki test (kilka minut)
    python train.py --dir test --games 4 --sims 8 --positions 200 --steps 10 --max-plies 60 --iterations 1

## Właściwy trening
    python train.py --adjudicate
Na samym procesorze zacznij od: `python train.py --adjudicate --games 16 --sims 50 --positions 1000`

Zatrzymanie: Ctrl+C. To samo polecenie wznawia trening. Przerwanie traci najwyżej bieżącą iterację.
Komputer nie może zasypiać (Windows: Ustawienia > System > Zasilanie > Uśpienie: Nigdy), laptop pod zasilaniem.

## Postępy
- `run/log.txt` – przebieg treningu, `run/partie.pgn` – wszystkie partie (otworzysz np. na lichess.org)
- `python play.py --test 20` – wynik przeciw losowym ruchom
- `python play.py` – grasz Ty

## Gdzie są zasady szachów?
W bibliotece `python-chess`: generuje wyłącznie legalne ruchy i wykrywa mat, pat i remisy.
Sieć nie dostaje żadnej wiedzy o strategii. Wyjątek: opcja `--adjudicate` po 300 półruchach
przyznaje wygraną stronie z przewagą materiału (przyspiesza początek nauki).
