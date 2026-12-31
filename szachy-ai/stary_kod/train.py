"""Samouczenie: graj ze sobą -> ucz sieć -> zapisz -> powtórz. Zatrzymanie: Ctrl+C."""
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
    if adjudicate:          # opcja: po limicie ruchów wygrywa wyraźna przewaga materiału
        diff = sum(VALUES.get(p.piece_type, 0) * (1 if p.color else -1)
                   for p in board.piece_map().values())
        return float(np.sign(diff)) if abs(diff) >= 3 else 0.0
    return 0.0


def play(net, games, args, device, out, pgn_path):
    """Rozgrywa partie równolegle, aż przybędzie wystarczająco nowych pozycji."""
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
            # na początku partii losuj (różnorodność), potem graj najlepszy ruch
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
            print(f"  partia: {len(g.history)} półruchów, wynik {record.headers['Result']}", flush=True)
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
    """Zapis przez plik tymczasowy: przerwanie nie uszkodzi poprzedniej wersji."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="run", help="folder na postępy")
    ap.add_argument("--games", type=int, default=32, help="partie grane równolegle")
    ap.add_argument("--sims", type=int, default=100, help="symulacje MCTS na ruch")
    ap.add_argument("--positions", type=int, default=2000, help="nowe pozycje na iterację")
    ap.add_argument("--steps", type=int, default=200, help="kroki uczenia na iterację")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--buffer", type=int, default=100_000, help="pamięć ostatnich pozycji")
    ap.add_argument("--max-plies", type=int, default=300)
    ap.add_argument("--adjudicate", action="store_true", help="po limicie ruchów rozstrzygaj materiałem")
    ap.add_argument("--hours", type=float, default=0, help="zakończ po tylu godzinach (0 = bez limitu)")
    ap.add_argument("--iterations", type=int, default=0, help="0 = bez limitu")
    args = ap.parse_args()

    if os.name == "nt":      # Windows: nie usypiaj komputera, dopóki trening działa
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
    if buf_path.exists():                     # plik tworzony wyłącznie przez ten program
        with open(buf_path, "rb") as f:
            buffer.extend(pickle.load(f))
    print(f"Urządzenie: {device}. Start od iteracji {it + 1}.", flush=True)

    games = [Game() for _ in range(args.games)]
    start, done = time.time(), 0
    try:
        while True:
            t = time.time()
            added, n, decisive = play(net, games, args, device, buffer, run / "partie.pgn")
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
            if it % 10 == 0:                   # kamienie milowe do porównań
                atomic_save(lambda p: torch.save(state, p), run / f"model_{it:05d}.pt")

            msg = (f"iteracja {it}: partie {n}, rozstrzygnięte {decisive}, pozycje {added}, "
                   f"błąd {loss:.3f}, {(time.time() - t) / 60:.1f} min")
            print(msg, flush=True)
            with open(run / "log.txt", "a", encoding="utf-8") as f:
                f.write(msg + "\n")
            if (args.iterations and done >= args.iterations) or \
               (args.hours and time.time() - start > args.hours * 3600):
                break
    except KeyboardInterrupt:
        print("\nZatrzymano. Postęp z ostatniej pełnej iteracji jest zapisany.")


if __name__ == "__main__":
    main()
