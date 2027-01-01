"""Learning with a teacher: Stockfish grades EVERY move separately. The game result does not count.

The bot plays various lines (also from positions of earlier lessons); in every position Stockfish
points out good moves and evaluates the chances, and the network fits to that. Stop: Ctrl+C."""
import argparse
import io
import math
import multiprocessing as mp
import os
import pickle
import queue
import random
import shutil
import signal
import sys
import time
import urllib.request
import zipfile
from collections import deque
from pathlib import Path

import chess
import chess.engine
import numpy as np
import torch

from engine import Net, encode, fused, move_index, to_tensor
from train import atomic_save, learn, snapshot

HERE = Path(__file__).resolve().parent
RELEASE = ("https://github.com/official-stockfish/Stockfish/releases/latest/download/"
           "stockfish-windows-x86-64-universal.zip")


def find_stockfish():
    """Returns the path to Stockfish; if missing, downloads it from the official GitHub (Windows)."""
    folder = HERE / "stockfish"
    for f in folder.rglob("stockfish*.exe"):
        return str(f)
    if os.name != "nt":
        path = shutil.which("stockfish") or "/usr/games/stockfish"
        if Path(path).exists():
            return path
        sys.exit("Install Stockfish or pass --stockfish PATH")
    print("Downloading Stockfish from the official GitHub...", flush=True)
    req = urllib.request.Request(RELEASE, headers={"User-Agent": "chess-ai"})
    with urllib.request.urlopen(req, timeout=600) as r:
        data = r.read()
    zipfile.ZipFile(io.BytesIO(data)).extractall(folder)
    return str(next(folder.rglob("stockfish*.exe")))


def centipawns(info):
    """Score in centipawns from the perspective of the side to move (mate = a large number)."""
    return info["score"].relative.score(mate_score=10_000)


def targets(infos, temperature=50.0):
    """Moves close to the best one get a large weight, weak ones almost zero."""
    moves = [i["pv"][0] for i in infos]
    cps = np.array([centipawns(i) for i in infos], dtype=np.float64)
    p = np.exp((cps - cps.max()) / temperature)
    return moves, cps, (p / p.sum()).astype(np.float32)


@torch.inference_mode()
def bot_move(net, board, temperature):
    logits, _ = net(to_tensor(encode(board)[None], "cpu"))
    moves = list(board.legal_moves)
    p = logits[0].numpy()[[move_index(m, board.turn) for m in moves]] / temperature
    p = np.exp(p - p.max())
    return moves[int(np.random.choice(len(moves), p=p / p.sum()))]


def new_start(sf, seen):
    """New line: a position from an earlier lesson or the start of a game with a varied opening."""
    if seen and random.random() < 0.3:
        return chess.Board(random.choice(seen))
    board = chess.Board()
    for _ in range(random.randrange(2, 9)):
        infos = sf.analyse(board, chess.engine.Limit(depth=4), multipv=6)
        best = centipawns(infos[0])
        ok = [i["pv"][0] for i in infos if best - centipawns(i) <= 80]
        board.push(random.choice(ok))
        if board.is_game_over():
            return chess.Board()
    return board


def lesson(net, sf, board, args):
    """One lesson. Returns samples (position, moves, weights, value), losses of the bot's moves, and positions."""
    samples, losses, fens, pending = [], [], [], None
    limit = chess.engine.Limit(depth=args.depth)
    for ply in range(args.length):
        if board.is_game_over() or board.is_repetition(3):
            break
        infos = sf.analyse(board, limit, multipv=args.lines)
        moves, cps, probs = targets(infos)
        best = float(cps.max())
        if pending is not None:                     # how much the bot's previous move lost
            losses.append(min(1000.0, max(0.0, pending + best)))
            pending = None
        idx = np.array([move_index(m, board.turn) for m in moves], dtype=np.int16)
        samples.append((encode(board), idx, probs, math.tanh(best / 400)))
        fens.append(board.fen())
        if abs(best) > 1500:                        # the game is decided - not worth more time
            break
        if random.random() < 0.8:
            move = bot_move(net, board, 1.0 if ply < 10 else 0.5)
            if move in moves:
                losses.append(min(1000.0, best - float(cps[moves.index(move)])))
            else:
                pending = best                      # graded after the next analysis
        else:
            move = moves[0]
        board.push(move)
    return samples, losses, fens


def worker(args, weights, results):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    torch.set_num_threads(1)
    seed = int.from_bytes(os.urandom(4), "little")
    random.seed(seed)
    np.random.seed(seed)
    sf = chess.engine.SimpleEngine.popen_uci(args.stockfish, setpgrp=True)
    sf.configure({"Threads": 1, "Hash": 64})
    net, play_net, state = Net(), None, weights.get()
    seen = deque(maxlen=5000)
    while True:
        while True:
            try:
                state = weights.get_nowait()
            except queue.Empty:
                break
        if state is not None:
            net.load_state_dict({k: torch.from_numpy(v) for k, v in state.items()})
            play_net, state = fused(net), None
        samples, losses, fens = lesson(play_net, sf, new_start(sf, seen), args)
        seen.extend(fens[::4])
        results.put((samples, losses))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="run_sf", help="progress of learning with the teacher")
    ap.add_argument("--start", default="run/model.pt", help="model to start from")
    ap.add_argument("--stockfish", help="path to the Stockfish executable")
    ap.add_argument("--depth", type=int, default=10, help="analysis depth of the teacher")
    ap.add_argument("--lines", type=int, default=5, help="how many top moves it grades")
    ap.add_argument("--length", type=int, default=100, help="longest lesson in plies")
    ap.add_argument("--positions", type=int, default=4000, help="new positions per iteration")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--buffer", type=int, default=200_000)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--iterations", type=int, default=0)
    args = ap.parse_args()

    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    args.stockfish = args.stockfish or find_stockfish()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cores = os.cpu_count() or 2
    n_workers = args.workers or max(1, min(cores // 2, 8))
    run = Path(args.dir)
    run.mkdir(exist_ok=True)
    ck_path, buf_path = run / "model.pt", run / "buffer.pkl"

    net = Net().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    iteration = 0
    source = ck_path if ck_path.exists() else Path(args.start)
    if source.exists():
        ck = torch.load(source, map_location=device, weights_only=True)
        net.load_state_dict(ck["model"])
        if source == ck_path:
            opt.load_state_dict(ck["opt"])
            iteration = ck["iteration"]
        print(f"Starting from model {source}.", flush=True)
    buffer = deque(maxlen=args.buffer)
    if buf_path.exists():                       # this file is created only by this program
        with open(buf_path, "rb") as f:
            buffer.extend(pickle.load(f))

    def dump_buffer():
        def write(p):
            with open(p, "wb") as f:
                pickle.dump(list(buffer), f, protocol=pickle.HIGHEST_PROTOCOL)
        atomic_save(write, buf_path)

    ctx = mp.get_context("spawn")
    results = ctx.Queue(maxsize=200)            # the teacher does not run too far ahead of the student
    inboxes = [ctx.Queue() for _ in range(n_workers)]
    procs = [ctx.Process(target=worker, args=(args, q, results), daemon=True) for q in inboxes]
    for p, q in zip(procs, inboxes):
        q.cancel_join_thread()
        p.start()
        q.put(snapshot(net))
    if device == "cpu":
        torch.set_num_threads(max(1, cores // 4))
    print(f"Students: {n_workers}, teacher depth: {args.depth}.", flush=True)

    done = 0
    try:
        while True:
            t, added, losses = time.time(), 0, []
            while added < args.positions:
                try:
                    samples, loss_list = results.get(timeout=5)
                except queue.Empty:
                    if not all(p.is_alive() for p in procs):
                        raise RuntimeError("A lesson process stopped working - see the error above.")
                    continue
                buffer.extend(samples)
                losses += loss_list
                added += len(samples)
                print(f"\r  positions collected: {added}/{args.positions}   ", end="", flush=True)
            err = learn(net, opt, buffer, args.steps, args.batch, device)
            state_np = snapshot(net)
            for q in inboxes:
                q.put(state_np)
            iteration += 1
            done += 1
            state = {"model": net.state_dict(), "opt": opt.state_dict(),
                     "cfg": net.cfg, "iteration": iteration}
            atomic_save(lambda p: torch.save(state, p), ck_path)
            if iteration % 10 == 0:
                dump_buffer()
            if iteration % 25 == 0:
                atomic_save(lambda p: torch.save(state, p), run / f"model_{iteration:05d}.pt")
            good = 100 * sum(x <= 50 for x in losses) / max(1, len(losses))
            mean = sum(losses) / max(1, len(losses))
            msg = (f"iteration {iteration}: good moves {good:.0f}%, mean loss {mean:.0f}, "
                   f"error {err:.3f}, {added / (time.time() - t):.0f} pos/s")
            print("\r" + msg, flush=True)
            with open(run / "log.txt", "a", encoding="utf-8") as f:
                f.write(msg + "\n")
            if args.iterations and done >= args.iterations:
                break
    except KeyboardInterrupt:
        print("\nStopped. Saving the lesson buffer...")
    finally:
        dump_buffer()
        for p in procs:
            p.terminate()


if __name__ == "__main__":
    main()
