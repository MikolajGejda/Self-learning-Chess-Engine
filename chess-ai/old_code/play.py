"""Play against the model (python play.py) or check progress (python play.py --test 20)."""
import argparse
import random

import chess

from engine import Node, load_net, search


def engine_move(net, board, sims):
    root = Node(0)
    search(net, [board], [root], sims, "cpu", noise=False)
    return max(root.children, key=lambda m: root.children[m].visits)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="run/model.pt")
    ap.add_argument("--sims", type=int, default=200)
    ap.add_argument("--color", choices=["white", "black"], default="white", help="your color")
    ap.add_argument("--test", type=int, default=0, help="number of games against random moves")
    args = ap.parse_args()
    net = load_net(args.model, "cpu")

    if args.test:
        score = {"wins": 0, "draws": 0, "losses": 0}
        for i in range(args.test):
            board, side = chess.Board(), i % 2 == 0
            while not board.is_game_over(claim_draw=True):
                board.push(engine_move(net, board, args.sims) if board.turn == side
                           else random.choice(list(board.legal_moves)))
            winner = board.outcome(claim_draw=True).winner
            score["draws" if winner is None else "wins" if winner == side else "losses"] += 1
            print(i + 1, score, flush=True)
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
            move = engine_move(net, board, args.sims)
            print("Engine:", board.san(move))
            board.push(move)
    print(board)
    print("Game over:", board.result(claim_draw=True))


if __name__ == "__main__":
    main()
