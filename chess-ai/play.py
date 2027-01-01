"""Play against the model: python play.py
Test against alpha-beta: python play.py --test 20 (add --tactics to test the bot with the tactical check)."""
import argparse
import os
import random

import chess
import torch

import tactics
from engine import Node, fused, load_net, search


def engine_move(net, board, sims, check=True):
    root = Node()
    search(net, [board], [root], sims, "cpu", noise=False)
    ranked = sorted(range(len(root.moves)), key=lambda i: (root.N[i], root.P[i]), reverse=True)
    moves = [root.moves[i] for i in ranked]
    return tactics.safe_move(board, moves) if check else moves[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="run_sf/model.pt" if os.path.exists("run_sf/model.pt")
                    else "run/model.pt")
    ap.add_argument("--sims", type=int, default=200)
    ap.add_argument("--color", choices=["white", "black"], default="white", help="your color")
    ap.add_argument("--test", type=int, default=0, help="number of test games")
    ap.add_argument("--opponent", choices=["alphabeta", "random"], default="alphabeta")
    ap.add_argument("--depth", type=int, default=2, help="depth of the alpha-beta opponent")
    ap.add_argument("--tactics", action="store_true", help="turn the tactical check on in tests")
    ap.add_argument("--no-tactics", action="store_true", help="turn the tactical check off in play")
    args = ap.parse_args()
    torch.set_num_threads(1)          # with single positions, many threads only slow things down
    net = fused(load_net(args.model, "cpu"))

    if args.test:
        score = {"wins": 0, "draws": 0, "losses": 0}
        for i in range(args.test):
            board, side = chess.Board(), i % 2 == 0
            # random opening (the same for both colors) so that games do not repeat
            rng = random.Random(i // 2)
            for _ in range(4):
                board.push(rng.choice(list(board.legal_moves)))
            while not board.is_game_over(claim_draw=True) and board.ply() < 300:
                if board.turn == side:
                    move = engine_move(net, board, args.sims, args.tactics)
                elif args.opponent == "random":
                    move = random.choice(list(board.legal_moves))
                else:
                    move = tactics.best_move(board, args.depth)
                board.push(move)
            outcome = board.outcome(claim_draw=True)
            winner = outcome.winner if outcome else None
            score["draws" if winner is None else "wins" if winner == side else "losses"] += 1
            print(i + 1, score, flush=True)
        points = score["wins"] + score["draws"] / 2
        print(f"Score: {points} / {args.test}")
        return

    board, human = chess.Board(), args.color == "white"
    while not board.is_game_over(claim_draw=True):
        print("\n" + str(board if human else board.transform(chess.flip_vertical).transform(chess.flip_horizontal)))
        if board.turn == human:
            text = input("Your move (e.g. e4, Nf3, e2e4; q = quit): ").strip()
            if text == "q":
                return
            try:
                try:
                    board.push_san(text)
                except ValueError:
                    board.push_uci(text)
            except ValueError:
                print("Illegal move.")
        else:
            move = engine_move(net, board, args.sims, not args.no_tactics)
            print("Engine:", board.san(move))
            board.push(move)
    print(board)
    print("Game over:", board.result(claim_draw=True))


if __name__ == "__main__":
    main()
