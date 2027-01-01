"""Run: python test_study.py"""
import random

import chess
import numpy as np
import torch

import arena
import train
from engine import Net, Node, encode, fused, move_index, search, to_tensor


def test_move_encoding_unique():
    for b in train.probe_positions(100, seed=1):
        ids = [move_index(m, b.turn) for m in b.legal_moves]
        assert len(ids) == len(set(ids))


def test_mirror_symmetry():
    for b in train.probe_positions(50, seed=2):
        m = b.mirror()
        assert (encode(b)[:12] == encode(m)[:12]).all()


def test_mcts_finds_mate():
    for fen, best in [("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", "a1a8"),
                      ("r5k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1", "a8a1")]:
        torch.manual_seed(0)
        root = Node()
        search(fused(Net(16, 1)), [chess.Board(fen)], [root], 400, "cpu", noise=False)
        assert root.best().uci() == best, root.best()


def test_results_sign():
    b = chess.Board()
    for u in "f2f3 e7e5 g2g4 d8h4".split():
        b.push_uci(u)
    assert train.white_result(b) == (-1.0, False)       # White is checkmated
    assert train.white_result(chess.Board("8/8/8/8/8/8/8/KQ5k b - - 0 1")) == (1.0, True)


def test_health_detects_dead_head():
    probe = train.probe_positions(64)
    x = to_tensor(np.stack([encode(b) for b in probe]), "cpu")
    signs = np.array([np.sign(train.material(b)) for b in probe])
    net = Net(16, 1)
    with torch.no_grad():
        net.value[5].weight.zero_()
    assert train.value_health(net, x, signs)[0] < train.DEAD_STD


def test_value_learns_and_survives_draws():
    """First 300 steps of draws only (this is how the old network died), then real results."""
    torch.manual_seed(0); random.seed(0)
    rng = np.random.default_rng(0)
    probe = train.probe_positions(512, seed=3)
    data = []
    for b in probe:
        ids = np.array([move_index(m, b.turn) for m in b.legal_moves], dtype=np.int16)
        z = float(np.sign(train.material(b)) * (1 if b.turn else -1))
        data.append((encode(b), ids, np.full(len(ids), 1 / len(ids), np.float32), z))
    net = Net(16, 1)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    draws = [d[:3] + (0.0,) for d in data]
    for _ in range(300):
        train.learn_step(net, opt, draws, 64, rng)
    for _ in range(300):
        _, lv = train.learn_step(net, opt, data, 64, rng)
    x = to_tensor(np.stack([d[0] for d in data]), "cpu")
    std, corr = train.value_health(net, x, np.array([d[3] for d in data]))
    assert std > 0.3 and corr > 0.8, (std, corr)


def test_discount_and_perspective():
    """The result fades with distance from the end of the game; its sign depends on the side to move."""
    turns = [True, False, True]
    assert np.allclose(train.value_targets(1.0, turns, 0.5), [0.25, -0.5, 1.0])
    assert np.allclose(train.value_targets(-1.0, turns, 1.0), [-1, 1, -1])


def test_arena_order_of_strength():
    s = arena.match("material1", "random", {}, 40, 1, seed=1)
    assert sum(s) / 40 > 0.7, sum(s) / 40


if __name__ == "__main__":
    torch.set_num_threads(1)
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name, flush=True)
