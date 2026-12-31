"""Zagraj z modelem (python play.py) albo sprawdź postęp (python play.py --test 20)."""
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
    ap.add_argument("--color", choices=["white", "black"], default="white", help="Twój kolor")
    ap.add_argument("--test", type=int, default=0, help="liczba partii przeciw losowym ruchom")
    args = ap.parse_args()
    net = load_net(args.model, "cpu")

    if args.test:
        score = {"wygrane": 0, "remisy": 0, "przegrane": 0}
        for i in range(args.test):
            board, side = chess.Board(), i % 2 == 0
            while not board.is_game_over(claim_draw=True):
                board.push(engine_move(net, board, args.sims) if board.turn == side
                           else random.choice(list(board.legal_moves)))
            winner = board.outcome(claim_draw=True).winner
            score["remisy" if winner is None else "wygrane" if winner == side else "przegrane"] += 1
            print(i + 1, score, flush=True)
        return

    board, human = chess.Board(), args.color == "white"
    while not board.is_game_over(claim_draw=True):
        print("\n" + str(board if human else board.transform(chess.flip_vertical).transform(chess.flip_horizontal)))
        if board.turn == human:
            text = input("Twój ruch (np. e4, Nf3, e2e4; q = koniec): ").strip()
            if text == "q":
                return
            try:
                try:
                    board.push_san(text)
                except ValueError:
                    board.push_uci(text)
            except ValueError:
                print("Niedozwolony ruch.")
        else:
            move = engine_move(net, board, args.sims)
            print("Silnik:", board.san(move))
            board.push(move)
    print(board)
    print("Koniec:", board.result(claim_draw=True))


if __name__ == "__main__":
    main()
