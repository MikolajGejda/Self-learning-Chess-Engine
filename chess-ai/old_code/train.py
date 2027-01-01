"""Self-play learning: play against yourself -> train the network -> save -> repeat. Stop: Ctrl+C."""
import argparse
import os
import pickle
import random
import time
from collections import deque
from pathlib import Path

import chess
import chess.pgn
import numpy as np
import torch
import torch.nn.functional as F

from engine import N_MOVES, Net, Node, encode, move_index, search, terminal_value, to_tensor

VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


class Game:
    def __init__(self):
        self.board, self.root, self.history = chess.Board(), Node(0), []


def white_result(board, adjudicate):
    v = terminal_value(board)
    if v is not None:
        return v if board.turn == chess.WHITE else -v
    if adjudicate:          # option: at the move limit a clear material advantage wins
        diff = sum(VALUES.get(p.piece_type, 0) * (1 if p.color else -1)
                   for p in board.piece_map().values())
        return float(np.sign(diff)) if abs(diff) >= 3 else 0.0
    return 0.0


def play(net, games, args, device, out, pgn_path):
    """Plays games in parallel until enough new positions are collected."""
    net.eval()
    added = finished = decisive = 0
    while added < args.positions:
        search(net, [g.board for g in games], [g.root for g in games], args.sims, device)
        for i, g in enumerate(games):
            moves = list(g.root.children)
            visits = np.array([g.root.children[m].visits for m in moves], dtype=np.float64)
            probs = visits / visits.sum()
            idx = np.array([move_index(m, g.board.turn) for m in moves], dtype=np.int16)
            g.history.append((encode(g.board), idx, probs.astype(np.float32), g.board.turn))
            # sample early in the game (diversity), then play the best move
            k = np.random.choice(len(moves), p=probs) if g.board.ply() < 30 else int(visits.argmax())
            g.board.push(moves[k])
            g.root = g.root.children[moves[k]]

            if terminal_value(g.board) is None and g.board.ply() < args.max_plies:
                continue
            z = white_result(g.board, args.adjudicate)
            for planes, idx, probs, turn in g.history:
                out.append((planes, idx, probs, z if turn == chess.WHITE else -z))
            added += len(g.history)
            finished += 1
            decisive += z != 0
            record = chess.pgn.Game.from_board(g.board)
            record.headers["Result"] = {1: "1-0", -1: "0-1", 0: "1/2-1/2"}[int(z)]
            with open(pgn_path, "a", encoding="utf-8") as f:
                print(record, end="\n\n", file=f)
            games[i] = Game()
            print(f"  game: {len(g.history)} plies, result {record.headers['Result']}", flush=True)
    return added, finished, decisive


def learn(net, opt, buffer, steps, batch, device):
    net.train()
    total = 0.0
    for _ in range(steps):
        sample = random.sample(buffer, min(batch, len(buffer)))
        x = to_tensor(np.stack([s[0] for s in sample]), device)
        pi = torch.zeros(len(sample), N_MOVES, device=device)
        for row, (_, idx, probs, _) in enumerate(sample):
            pi[row, torch.from_numpy(idx.astype(np.int64)).to(device)] = torch.from_numpy(probs).to(device)
        z = torch.tensor([s[3] for s in sample], dtype=torch.float32, device=device)
        logits, value = net(x)
        loss = -(pi * F.log_softmax(logits, 1)).sum(1).mean() + F.mse_loss(value, z)
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item()
    return total / steps


def atomic_save(write, path):
    """Save through a temporary file: an interruption will not damage the previous version."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="run", help="folder for progress files")
    ap.add_argument("--games", type=int, default=32, help="games played in parallel")
    ap.add_argument("--sims", type=int, default=100, help="MCTS simulations per move")
    ap.add_argument("--positions", type=int, default=2000, help="new positions per iteration")
    ap.add_argument("--steps", type=int, default=200, help="training steps per iteration")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--buffer", type=int, default=100_000, help="memory of the latest positions")
    ap.add_argument("--max-plies", type=int, default=300)
    ap.add_argument("--adjudicate", action="store_true", help="decide by material at the move limit")
    ap.add_argument("--hours", type=float, default=0, help="stop after this many hours (0 = no limit)")
    ap.add_argument("--iterations", type=int, default=0, help="0 = no limit")
    args = ap.parse_args()

    if os.name == "nt":      # Windows: keep the computer awake while training runs
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    run = Path(args.dir)
    run.mkdir(exist_ok=True)
    ck_path, buf_path = run / "model.pt", run / "buffer.pkl"

    net = Net().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    it = 0
    if ck_path.exists():
        ck = torch.load(ck_path, map_location=device, weights_only=True)
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        it = ck["iteration"]
    buffer = deque(maxlen=args.buffer)
    if buf_path.exists():                     # this file is created only by this program
        with open(buf_path, "rb") as f:
            buffer.extend(pickle.load(f))
    print(f"Device: {device}. Starting from iteration {it + 1}.", flush=True)

    games = [Game() for _ in range(args.games)]
    start, done = time.time(), 0
    try:
        while True:
            t = time.time()
            added, n, decisive = play(net, games, args, device, buffer, run / "games.pgn")
            loss = learn(net, opt, buffer, args.steps, args.batch, device)
            it += 1
            done += 1
            state = {"model": net.state_dict(), "opt": opt.state_dict(),
                     "cfg": net.cfg, "iteration": it}
            atomic_save(lambda p: torch.save(state, p), ck_path)

            def dump(p):
                with open(p, "wb") as f:
                    pickle.dump(list(buffer), f, protocol=pickle.HIGHEST_PROTOCOL)
            atomic_save(dump, buf_path)
            if it % 10 == 0:                   # milestones for comparisons
                atomic_save(lambda p: torch.save(state, p), run / f"model_{it:05d}.pt")

            msg = (f"iteration {it}: games {n}, decisive {decisive}, positions {added}, "
                   f"loss {loss:.3f}, {(time.time() - t) / 60:.1f} min")
            print(msg, flush=True)
            with open(run / "log.txt", "a", encoding="utf-8") as f:
                f.write(msg + "\n")
            if (args.iterations and done >= args.iterations) or \
               (args.hours and time.time() - start > args.hours * 3600):
                break
    except KeyboardInterrupt:
        print("\nStopped. Progress from the last full iteration is saved.")


if __name__ == "__main__":
    main()
