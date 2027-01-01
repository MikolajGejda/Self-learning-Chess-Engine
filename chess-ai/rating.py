"""Approximate Elo of the bot on its OWN scale: python rating.py
Anchor: random player = 250 (an assumption). The others were derived from games between them.
This is NOT FIDE, Lichess or Chess.com Elo - it is meant for tracking progress."""
import argparse
import datetime
import math
import os
import random
from pathlib import Path

import chess
import torch

import tactics
from engine import fused, load_net
from play import engine_move

ANCHORS = {"random": (250, None), "alpha-beta 1": (590, 1), "alpha-beta 2": (605, 2)}


def expected(a, b):
    return 1 / (1 + 10 ** ((b - a) / 400))


def fit(results):
    """Elo that best fits the results [(opponent_elo, points 0/0.5/1)] and its margin."""
    lo, hi = -500.0, 1800.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if sum(s - expected(mid, o) for o, s in results) > 0:
            lo = mid
        else:
            hi = mid
    info = sum(expected(lo, o) * (1 - expected(lo, o)) for o, _ in results)
    margin = 1.96 * 400 / math.log(10) / math.sqrt(info) if info else float("inf")
    return lo, margin


def play_one(net, i, depth, args):
    board, side = chess.Board(), i % 2 == 0
    rng = random.Random(i // 2)                  # the same opening for both colors
    for _ in range(4):
        board.push(rng.choice(list(board.legal_moves)))
    while not board.is_game_over(claim_draw=True) and board.ply() < 300:
        if board.turn == side:
            move = engine_move(net, board, args.sims, args.tactics)
        elif depth is None:
            move = random.choice(list(board.legal_moves))
        else:
            move = tactics.best_move(board, depth)
        board.push(move)
    outcome = board.outcome(claim_draw=True)
    winner = outcome.winner if outcome else None
    return 0.5 if winner is None else float(winner == side)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="run_sf/model.pt" if os.path.exists("run_sf/model.pt")
                    else "run/model.pt")
    ap.add_argument("--games", type=int, default=12, help="games against each opponent")
    ap.add_argument("--sims", type=int, default=100)
    ap.add_argument("--tactics", action="store_true", help="measure the bot with the tactical check")
    args = ap.parse_args()
    torch.set_num_threads(1)
    iteration = torch.load(args.model, map_location="cpu", weights_only=True)["iteration"]
    net = fused(load_net(args.model, "cpu"))
    kind = "network+tactics" if args.tactics else "network only"
    print(f"Iteration {iteration}, {kind}.")

    results = []
    for name, (elo, depth) in ANCHORS.items():
        points = 0.0
        for i in range(args.games):
            s = play_one(net, i, depth, args)
            results.append((elo, s))
            points += s
            print(f"  {name}: {points}/{i + 1}", flush=True)

    rating, margin = fit(results)
    total = sum(s for _, s in results)
    if total == len(results):
        text = "off the scale: wins everything (above approx. 900)"
    elif total == 0:
        text = "off the scale: loses everything"
    else:
        text = f"{rating:.0f} (+/- {margin:.0f})"
    print(f"\nApproximate Elo: {text}")

    path = Path(args.model).parent / "elo.csv"
    new = not path.exists()
    with open(path, "a", encoding="utf-8") as f:
        if new:
            f.write("date;iteration;mode;elo;margin;points;games\n")
        f.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M};{iteration};{kind};{rating:.0f};"
                f"{margin:.0f};{total};{len(results)}\n")


if __name__ == "__main__":
    main()
