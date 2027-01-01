"""Self-play learning: play against yourself -> train the network -> save -> repeat. Stop: Ctrl+C."""
import argparse
import multiprocessing as mp
import os
import pickle
import queue
import random
import signal
import time
from collections import deque
from pathlib import Path

import chess
import chess.pgn
import numpy as np
import torch
import torch.nn.functional as F

from engine import (N_MOVES, Net, Node, encode, fused, move_index, search, terminal_value,
                    to_tensor)

VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


class Game:
    def __init__(self):
        self.board, self.root, self.history = chess.Board(), Node(), []


def white_result(board, adjudicate):
    v = terminal_value(board)
    if v is not None:
        return v if board.turn == chess.WHITE else -v
    if adjudicate:          # option: at the move limit a clear material advantage wins
        diff = sum(VALUES.get(p.piece_type, 0) * (1 if p.color else -1)
                   for p in board.piece_map().values())
        return float(np.sign(diff)) if abs(diff) >= 3 else 0.0
    return 0.0


def value_targets(z_white, searched, turns, lookahead, weight):
    """Training target for the value: partly the game result, partly the opinion of the search
    `lookahead` plies later. Everything from the perspective of the side to move."""
    white = [q if turn == chess.WHITE else -q for q, turn in zip(searched, turns)]
    out = []
    for t, turn in enumerate(turns):
        later = white[t + lookahead] if t + lookahead < len(white) else z_white
        v = (1 - weight) * z_white + weight * later
        out.append(float(v if turn == chess.WHITE else -v))
    return out


def step(net, games, args, device, cache):
    """One move in every game. Returns the finished games."""
    search(net, [g.board for g in games], [g.root for g in games], args.sims, device, cache=cache)
    done = []
    for i, g in enumerate(games):
        root = g.root
        visits = np.array(root.N, dtype=np.float64)
        probs = visits / visits.sum()
        idx = np.array([move_index(m, g.board.turn) for m in root.moves], dtype=np.int16)
        searched = -sum(root.W) / max(1, sum(root.N))     # value of the position according to the search
        g.history.append((encode(g.board), idx, probs.astype(np.float32), g.board.turn, searched))
        # sample early in the game (diversity), then play the best move
        k = int(np.random.choice(len(probs), p=probs)) if g.board.ply() < 30 else int(visits.argmax())
        g.board.push(root.moves[k])
        g.root = root.child(k)

        if terminal_value(g.board) is None and g.board.ply() < args.max_plies:
            continue
        z = white_result(g.board, args.adjudicate)
        targets = value_targets(z, [h[4] for h in g.history], [h[3] for h in g.history],
                                args.lookahead, args.search_weight)
        samples = [(h[0], h[1], h[2], v) for h, v in zip(g.history, targets)]
        record = chess.pgn.Game.from_board(g.board)
        record.headers["Result"] = {1: "1-0", -1: "0-1", 0: "1/2-1/2"}[int(z)]
        done.append((samples, str(record), record.headers["Result"]))
        games[i] = Game()
    return done


def worker(args, n_games, weights, results):
    """Separate process: only plays. Picks up new weights between moves."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)      # Ctrl+C is handled by the main process
    torch.set_num_threads(1)
    np.random.seed(int.from_bytes(os.urandom(4), "little"))
    device = args.device
    net = Net().to(device)
    state = weights.get()
    games, cache, play_net = [Game() for _ in range(n_games)], {}, None
    while True:
        while True:                                   # keep only the newest weights
            try:
                state = weights.get_nowait()
            except queue.Empty:
                break
        if state is not None:
            net.load_state_dict({k: torch.from_numpy(v) for k, v in state.items()})
            play_net, state = fused(net), None
            cache.clear()
        if len(cache) > 50_000:
            cache.clear()
        for item in step(play_net, games, args, device, cache):
            results.put(item)


def snapshot(net):
    return {k: v.detach().cpu().numpy().copy() for k, v in net.state_dict().items()}


def collect(results, procs, args, out, pgn_path):
    """Waits until the processes deliver enough new positions."""
    added = finished = decisive = 0
    while added < args.positions or not results.empty():
        try:
            samples, pgn, result = results.get(timeout=5)
        except queue.Empty:
            if not all(p.is_alive() for p in procs):
                raise RuntimeError("A playing process stopped working - see the error above.")
            continue
        out.extend(samples)
        added += len(samples)
        finished += 1
        decisive += result != "1/2-1/2"
        with open(pgn_path, "a", encoding="utf-8") as f:
            f.write(pgn + "\n\n")
        print(f"  game: {len(samples)} plies, result {result}", flush=True)
    return added, finished, decisive


def learn(net, opt, buffer, steps, batch, device):
    net.train()
    data = list(buffer)                        # random access is faster for a list than for a deque
    total = 0.0
    for _ in range(steps):
        sample = random.sample(data, min(batch, len(data)))
        x = to_tensor(np.stack([s[0] for s in sample]), device)
        pi = np.zeros((len(sample), N_MOVES), dtype=np.float32)
        for row, (_, idx, probs, _) in enumerate(sample):
            pi[row, idx] = probs
        pi = torch.from_numpy(pi).to(device)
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
    ap.add_argument("--sims", type=int, default=200, help="MCTS simulations per move")
    ap.add_argument("--positions", type=int, default=2000, help="new positions per iteration")
    ap.add_argument("--steps", type=int, default=200, help="training steps per iteration")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--buffer", type=int, default=100_000, help="memory of the latest positions")
    ap.add_argument("--max-plies", type=int, default=300)
    ap.add_argument("--adjudicate", action="store_true", help="decide by material at the move limit")
    ap.add_argument("--hours", type=float, default=0, help="stop after this many hours (0 = no limit)")
    ap.add_argument("--iterations", type=int, default=0, help="0 = no limit")
    ap.add_argument("--workers", type=int, default=0, help="playing processes (0 = choose automatically)")
    ap.add_argument("--lookahead", type=int, default=6, help="how many plies later to take the value from")
    ap.add_argument("--search-weight", type=float, default=0.5,
                    help="share of that value in the training target (0 = game result only)")
    args = ap.parse_args()

    if os.name == "nt":      # Windows: keep the computer awake while training runs
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    args.device = device
    cores = os.cpu_count() or 2
    n_workers = args.workers or (1 if device != "cpu" else max(1, min(cores // 2, 8)))
    n_workers = max(1, min(n_workers, args.games))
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

    ctx = mp.get_context("spawn")
    results = ctx.Queue()
    inboxes = [ctx.Queue() for _ in range(n_workers)]
    procs = [ctx.Process(target=worker, args=(args, max(1, args.games // n_workers), q, results),
                         daemon=True) for q in inboxes]
    for p, q in zip(procs, inboxes):
        q.cancel_join_thread()          # do not block program shutdown
        p.start()
        q.put(snapshot(net))
    if device == "cpu" and n_workers > 1:
        torch.set_num_threads(max(1, cores // 4))       # leave cores for the players
    print(f"Playing processes: {n_workers}.", flush=True)

    start, done = time.time(), 0
    try:
        while True:
            t = time.time()
            added, n, decisive = collect(results, procs, args, buffer, run / "games.pgn")
            loss = learn(net, opt, buffer, args.steps, args.batch, device)
            state_np = snapshot(net)
            for q in inboxes:
                q.put(state_np)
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
                   f"loss {loss:.3f}, {(time.time() - t) / 60:.1f} min, {added / (time.time() - t):.0f} pos/s")
            print(msg, flush=True)
            with open(run / "log.txt", "a", encoding="utf-8") as f:
                f.write(msg + "\n")
            if (args.iterations and done >= args.iterations) or \
               (args.hours and time.time() - start > args.hours * 3600):
                break
    except KeyboardInterrupt:
        print("\nStopped. Progress from the last full iteration is saved.")
    finally:
        for p in procs:
            p.terminate()


if __name__ == "__main__":
    main()
