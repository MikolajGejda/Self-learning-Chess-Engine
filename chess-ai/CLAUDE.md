# Chess AI: handover from the chat (as of 2026-12-30)

We talk in Polish. The project owner wants to become an expert in this topic: explain things so that they could explain them to someone else.

## Goal (the owner's words)
- Their own chess AI engine that **learns by playing games against itself**.
- Research question: **what setting of move analysis depth (versus the number of games played) makes the engine learn the fastest?**
- Ultimately a scientific publication on this topic. First, valuable experiments and a lot of data.
- Latest decision (2026-12-30): no more Stockfish in training, the project is about self-play.
  Not settled: whether Stockfish may stay purely as a measuring tool in tests (not as a teacher). Ask.

## First things first: the position value is dead
- In `run/model.pt` and `run_sf/model.pt` the value head gives the same number for every position: 0 of the 128 neurons of layer `net.value[3]` ever activate.
- Self-play iteration 10: worked (105/128). Iteration 69: partially (57/128). From iteration 100: dead.
- Likely, unconfirmed cause: value targets from drawn games (0) pulled the ReLU neurons down permanently.
- **Do not run `START.bat` on these models without the fix.** In every iteration, check the standard deviation of the value on a fixed set of positions.
- Fix verified for learning with Stockfish: re-initialize `net.value[0]`, `[3]`, `[5]` and remove their state from the optimizer. Whether it holds up in self-play is unknown.

## Files
- `engine.py` network (6 blocks, 64 channels) and MCTS; `train.py` self-play learning; `play.py`, `tactics.py` playing; `rating.py` Elo estimate.
- `teach.py` / `TEACH.bat` learning with Stockfish (folder `run_sf`); `pretrain.py` / `LEARN_LICHESS.bat` Lichess games.
- `run/` self-play and Lichess (579 iterations, before Stockfish).
- `run_sf/model.pt` after 134 iterations with Stockfish; `run_sf/model_fixed.pt` the same network with a repaired value head (not swapped in).
- `..\eksperymenty-szachy\` results (on the owner's laptop, not in this repository): `PODSUMOWANIE.md` (summary), plots, `kod_i_dane.zip` (experiment scripts).

Note for pure self-play: the weights in `run_sf` come from learning from Stockfish. The starting point is either `run/model.pt` with a repaired value head or a network from scratch. The owner decides.

## Status
No training has been running since 2026-12-29 14:11.

## What has been measured (teacher = Stockfish, NOT self-play)
2-core server, short runs, 2-4 repeats. Loss in centipawns, lower = better.
- From scratch, 24 min: teacher depth 4 -> 113, depth 10 -> 157.
- On the owner's model after the fix, 8 min, with search: depth 4 -> 59, 6 -> 58, 10 -> 73.
- Fixed bot versus the current one, 40 games: 32 wins, 8 draws, 0 losses (without the tactical check from `tactics.py`).

These results **do not answer** the self-play question. There, "depth" is the number of MCTS simulations per move (`--sims`), which has not been studied yet.

## Proposed next experiment (not approved yet)
1. Common start, the same wall-clock time, `--sims` in {25, 50, 100, 200, 400} plus a mixed variant (most moves shallow, some deep, as in KataGo).
2. Separately, the number of training steps: on a CPU, `START.bat` makes 200 steps per 1000 new positions, so each position is reused about 51 times on average. When learning with Stockfish, reusing positions too often hurt.
3. At least 3 repeats, a fixed test set and matches between models; repeat at several strength levels.
4. The laptop is faster or slower than the server used for the measurements: first measure positions per second for each `--sims`.
