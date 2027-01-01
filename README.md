# Self-learning Chess Engine

A chess engine in Python (python-chess + PyTorch) that learns in the AlphaZero style: a neural network plus MCTS search.

- `chess-ai/`: the first engine. Code, training logs, the games it played (`run/games.pgn`) and saved models. `run/` is self-play plus learning from Lichess games, `run_sf/` is learning from Stockfish evaluations. See `chess-ai/README.md` for how to run it.
- `self-play-study/`: a newer engine and the scripts for studying how many simulations per move give the fastest learning in pure self-play. Start: `START_STUDY.bat`.

The repository does not contain the `.venv` environment (the `START` files create it), the buffers of training positions (`buffer*.pkl`, up to 269 MB) or the Stockfish program (`teach.py` downloads it).
