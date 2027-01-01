# Chess AI (learning by playing against itself, AlphaZero style)

## Windows: the easiest way
Double-click `START.bat` (installs, tests, trains). `PLAY.bat` lets you play against the model.
Keep the laptop plugged in and its lid open.

## Installation (Python 3.10+)
    python -m venv .venv
    .venv\Scripts\activate          (Windows)
    source .venv/bin/activate       (Mac/Linux)
    pip install -r requirements.txt

NVIDIA card: install PyTorch with CUDA support following https://pytorch.org/get-started/locally/

## Quick test (a few minutes)
    python train.py --dir test --games 4 --sims 8 --positions 200 --steps 10 --max-plies 60 --iterations 1

## Actual training
    python train.py --adjudicate
On a CPU only, start with: `python train.py --adjudicate --games 16 --sims 50 --positions 1000`

Stop: Ctrl+C. The same command resumes training. An interruption loses at most the current iteration.
The computer must not go to sleep (Windows: Settings > System > Power > Sleep: Never), and a laptop should be plugged in.

## Progress
- `run/log.txt` – training log, `run/games.pgn` – all games (you can open them e.g. on lichess.org)
- `python play.py --test 20 --opponent random` – score against random moves
- `python play.py` – you play

## Where are the rules of chess?
In the `python-chess` library: it generates only legal moves and detects checkmate, stalemate and draws.
The network gets no knowledge of strategy. Exception: after 300 plies the `--adjudicate` option
awards the win to the side with a material advantage (this speeds up early learning).
