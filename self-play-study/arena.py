"""Matches between models: the same openings with both colors, a fixed number of simulations for everyone.

python arena.py --out matches.jsonl --games 20 --sims 50 --pairs pairs.txt
A player is a path to a model or one of: random, material1, material2 (alpha-beta on material only).
"""
import argparse
import json
import random

import chess
import numpy as np
import torch

from engine import Node, fused, load_net, search, terminal_value
from train import material

INF = 10_000


def alphabeta(board, depth, a, b):
    v = terminal_value(board)
    if v is not None:
        return int(v * (1000 + depth))
    if depth == 0:
        return material(board) * (1 if board.turn else -1)
    for m in board.legal_moves:
        board.push(m)
        s = -alphabeta(board, depth - 1, -b, -a)
        board.pop()
        if s >= b:
            return s
        a = max(a, s)
    return a


def scripted_move(kind, board, rng):
    moves = list(board.legal_moves)
    if kind == "random":
        return rng.choice(moves)
    best, top = -INF, []
    for m in moves:
        board.push(m)
        s = -alphabeta(board, int(kind[-1]) - 1, -INF, INF)
        board.pop()
        if s > best:
            best, top = s, [m]
        elif s == best:
            top.append(m)
    return rng.choice(top)


def opening(seed, plies=6):
    rng = random.Random(seed)
    while True:
        b = chess.Board()
        for _ in range(plies):
            moves = list(b.legal_moves)
            if not moves:
                break
            b.push(rng.choice(moves))
        if terminal_value(b) is None and abs(material(b)) < 1:
            return b


def match(p1, p2, nets, games, sims, seed, max_plies=200):
    """Points of p1 in consecutive games (1 / 0.5 / 0). Games 2k and 2k+1 share the same opening."""
    rng = random.Random(seed)
    boards = [opening(seed * 1000 + i // 2) for i in range(games)]
    p1_white = [i % 2 == 0 for i in range(games)]
    score, caches = [None] * games, {p1: {}, p2: {}}
    while any(s is None for s in score):
        groups = {p1: [], p2: []}
        for i, b in enumerate(boards):
            if score[i] is None:
                groups[p1 if (b.turn == chess.WHITE) == p1_white[i] else p2].append(i)
        for player, idx in groups.items():
            if not idx:
                continue
            if player in nets:
                roots = [Node() for _ in idx]
                search(nets[player], [boards[i] for i in idx], roots, sims, "cpu",
                       noise=False, cache=caches[player])
                chosen = [r.best() for r in roots]
            else:
                chosen = [scripted_move(player, boards[i], rng) for i in idx]
            for i, m in zip(idx, chosen):
                b = boards[i]
                b.push(m)
                v = terminal_value(b)
                if v is None and b.ply() < max_plies:
                    continue
                if v is None:                       # move limit: material advantage, as in training
                    d = material(b)
                    white = float(np.sign(d)) if abs(d) >= 3 else 0.0
                else:
                    white = v if b.turn == chess.WHITE else -v
                score[i] = (1 + (white if p1_white[i] else -white)) / 2
    return score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True, help="file: player1 player2 on each line")
    ap.add_argument("--out", required=True)
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--sims", type=int, default=50)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    args = ap.parse_args()
    assert args.games % 2 == 0, "even number of games: each opening is played with both colors"
    torch.set_num_threads(1)
    pairs = [l.split() for l in open(args.pairs) if l.strip()]
    nets = {}
    with open(args.out, "a") as f:
        for k, (a, b) in enumerate(pairs):
            if k % args.shards != args.shard:
                continue
            for p in (a, b):
                if p.endswith(".pt") and p not in nets:
                    nets[p] = fused(load_net(p, "cpu"))
            s = match(a, b, nets, args.games, args.sims, seed=k + 1)
            f.write(json.dumps(dict(a=a, b=b, sims=args.sims, score=s)) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
