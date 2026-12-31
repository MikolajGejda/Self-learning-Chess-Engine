"""Nauka na partiach ludzi z Lichess (baza CC0). Potem dalej uczy sie przez train.py."""
import argparse
import io
import os
import urllib.request
from pathlib import Path

import chess
import chess.pgn
import numpy as np
import torch
import torch.nn.functional as F

from engine import N_PLANES, Net, encode, move_index, to_tensor

URL = "https://database.lichess.org/standard/lichess_db_standard_rated_2016-01.pgn.zst"
RESULTS = {"1-0": 1, "0-1": -1, "1/2-1/2": 0}


def open_pgn(args):
    """Czyta strumieniowo: pobiera tylko tyle pliku, ile potrzeba."""
    if args.pgn and not args.pgn.endswith(".zst"):
        return open(args.pgn, encoding="utf-8", errors="replace")
    import zstandard
    if args.pgn:
        raw = open(args.pgn, "rb")
    else:
        req = urllib.request.Request(args.url, headers={"User-Agent": "szachy-ai"})
        raw = urllib.request.urlopen(req, timeout=60)
    stream = zstandard.ZstdDecompressor().stream_reader(raw)
    return io.TextIOWrapper(stream, encoding="utf-8", errors="replace")


def good(headers, min_elo):
    try:
        elo = min(int(headers["WhiteElo"]), int(headers["BlackElo"]))
    except (KeyError, ValueError):
        return False
    base = headers.get("TimeControl", "0").split("+")[0]
    return (elo >= min_elo and headers.get("Result") in RESULTS
            and base.isdigit() and int(base) >= 180        # bez partii bullet
            and headers.get("Termination") in ("Normal", "Time forfeit"))


class GoodGames(chess.pgn.GameBuilder):
    """Odrzuca slabe partie juz po naglowku, bez parsowania ich ruchow."""
    min_elo = 0

    def end_headers(self):
        return None if good(self.game.headers, self.min_elo) else chess.pgn.SKIP


def collect(args):
    GoodGames.min_elo = args.min_elo
    n = args.positions
    x = np.zeros((n, N_PLANES, 8, 8), dtype=np.uint8)
    move = np.zeros(n, dtype=np.int64)
    z = np.zeros(n, dtype=np.float32)
    count = games = 0
    with open_pgn(args) as f:
        while count < n:
            game = chess.pgn.read_game(f, Visitor=GoodGames)
            if game is None:
                break
            if not good(game.headers, args.min_elo) or game.errors:
                continue
            board, result = game.board(), RESULTS[game.headers["Result"]]
            for m in game.mainline_moves():
                if count >= n:
                    break
                x[count] = encode(board)
                move[count] = move_index(m, board.turn)
                z[count] = result if board.turn == chess.WHITE else -result
                board.push(m)
                count += 1
            games += 1
            if games % 500 == 0:
                print(f"  wczytane partie: {games}, pozycje: {count}/{n}", flush=True)
    print(f"Razem {games} partii, {count} pozycji.", flush=True)
    return x[:count], move[:count], z[:count]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="run")
    ap.add_argument("--url", default=URL)
    ap.add_argument("--pgn", help="wlasny plik .pgn lub .pgn.zst zamiast pobierania")
    ap.add_argument("--positions", type=int, default=400_000)
    ap.add_argument("--min-elo", type=int, default=1800)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=256)
    args = ap.parse_args()

    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run = Path(args.dir)
    run.mkdir(exist_ok=True)
    path = run / "model.pt"

    x, move, z = collect(args)
    if len(move) < 2 * args.batch:
        raise SystemExit("Za malo pozycji - sprawdz plik lub obniz --min-elo.")

    net = Net().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    iteration = 0
    if path.exists():
        ck = torch.load(path, map_location=device, weights_only=True)
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        iteration = ck["iteration"]
        backup = run / "model_przed_lichess.pt"
        if not backup.exists():
            torch.save(ck, backup)
    # stare, slabe partie z samouczenia nie powinny wracac do treningu
    buf = run / "buffer.pkl"
    if buf.exists():
        os.replace(buf, run / "buffer_stary.pkl")

    n_val = max(args.batch, len(move) // 50)           # ostatnie 2% tylko do sprawdzianu
    n_train = len(move) - n_val
    rng = np.random.default_rng(0)
    for epoch in range(args.epochs):
        net.train()
        order = rng.permutation(n_train)
        steps = n_train // args.batch
        total = 0.0
        for s in range(steps):
            i = order[s * args.batch:(s + 1) * args.batch]
            logits, value = net(to_tensor(x[i], device))
            loss = (F.cross_entropy(logits, torch.from_numpy(move[i]).to(device))
                    + F.mse_loss(value, torch.from_numpy(z[i]).to(device)))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
            if (s + 1) % 100 == 0:
                print(f"  epoka {epoch + 1}/{args.epochs}, krok {s + 1}/{steps}, "
                      f"blad {total / (s + 1):.3f}", flush=True)
        net.eval()
        hits = 0
        with torch.no_grad():
            for a in range(n_train, len(move), args.batch):
                logits, _ = net(to_tensor(x[a:a + args.batch], device))
                hits += (logits.argmax(1).cpu().numpy() == move[a:a + args.batch]).sum()
        tmp = run / "model.pt.tmp"
        torch.save({"model": net.state_dict(), "opt": opt.state_dict(),
                    "cfg": net.cfg, "iteration": iteration}, tmp)
        os.replace(tmp, path)
        print(f"Epoka {epoch + 1} zapisana. Trafiony ruch czlowieka: {100 * hits / n_val:.1f}%", flush=True)


if __name__ == "__main__":
    main()
