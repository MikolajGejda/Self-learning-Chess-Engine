# Self-learning Chess Engine

Silnik szachowy w Pythonie (python-chess + PyTorch), który uczy się w stylu AlphaZero: sieć neuronowa i przeszukiwanie MCTS.

- `szachy-ai/`: pierwszy silnik. Kod, zapis przebiegu nauki, rozegrane partie (`run/partie.pgn`) i zapisane modele. `run/` to gra z samym sobą oraz nauka na partiach z Lichess, `run_sf/` to nauka z ocenami Stockfisha. Uruchamianie opisuje `szachy-ai/README.md`.
- `badanie-samouczenia/`: nowszy silnik i skrypty do badania, ile symulacji na ruch daje najszybszą naukę przy czystej grze z samym sobą. Start: `START_BADANIE.bat`.

W repozytorium nie ma środowiska `.venv` (tworzą je pliki `START`), buforów pozycji treningowych (`buffer*.pkl`, do 269 MB) ani programu Stockfish (pobiera go `teach.py`).
