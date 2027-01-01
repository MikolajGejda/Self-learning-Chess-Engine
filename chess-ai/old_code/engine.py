"""Rules (python-chess), position encoding, neural network and MCTS search."""
import math

import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_PLANES = 19          # input planes of the network
N_MOVES = 73 * 64      # move encoding as in AlphaZero

DIRS = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]
KNIGHT = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]


def move_index(move: chess.Move, turn: chess.Color) -> int:
    """Move index from the perspective of the side to move."""
    a, b = move.from_square, move.to_square
    if turn == chess.BLACK:                       # flip the board for Black
        a, b = chess.square_mirror(a), chess.square_mirror(b)
    dx = chess.square_file(b) - chess.square_file(a)
    dy = chess.square_rank(b) - chess.square_rank(a)
    if move.promotion and move.promotion != chess.QUEEN:
        piece = [chess.KNIGHT, chess.BISHOP, chess.ROOK].index(move.promotion)
        plane = 64 + piece * 3 + (dx + 1)
    elif (dx, dy) in KNIGHT:
        plane = 56 + KNIGHT.index((dx, dy))
    else:
        dist = max(abs(dx), abs(dy))
        plane = DIRS.index((dx // dist, dy // dist)) * 7 + dist - 1
    return plane * 64 + a


def encode(board: chess.Board) -> np.ndarray:
    """Position -> 19x8x8 array (uint8), always from the perspective of the side to move."""
    x = np.zeros((N_PLANES, 8, 8), dtype=np.uint8)
    us = board.turn
    for sq, piece in board.piece_map().items():
        if us == chess.BLACK:
            sq = chess.square_mirror(sq)
        plane = piece.piece_type - 1 + (0 if piece.color == us else 6)
        x[plane, sq // 8, sq % 8] = 1
    for i, color in enumerate((us, not us)):
        x[12 + 2 * i] = board.has_kingside_castling_rights(color)
        x[13 + 2 * i] = board.has_queenside_castling_rights(color)
    if board.ep_square is not None:
        sq = board.ep_square if us == chess.WHITE else chess.square_mirror(board.ep_square)
        x[16, sq // 8, sq % 8] = 1
    x[17] = min(board.halfmove_clock, 100)        # fifty-move rule
    x[18] = board.is_repetition(2)                # the position has been repeated
    return x


def to_tensor(planes: np.ndarray, device) -> torch.Tensor:
    t = torch.from_numpy(planes).to(device).float()
    t[:, 17] /= 100.0
    return t


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(c)
        self.c2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(c)

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        return F.relu(x + self.b2(self.c2(y)))


class Net(nn.Module):
    """Two heads: which moves look promising and who is winning."""
    def __init__(self, channels=64, blocks=6):
        super().__init__()
        self.cfg = {"channels": channels, "blocks": blocks}
        self.stem = nn.Sequential(nn.Conv2d(N_PLANES, channels, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(channels), nn.ReLU())
        self.body = nn.Sequential(*[Block(channels) for _ in range(blocks)])
        self.policy = nn.Conv2d(channels, 73, 1)
        self.value = nn.Sequential(nn.Conv2d(channels, 4, 1), nn.ReLU(), nn.Flatten(),
                                   nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 1), nn.Tanh())

    def forward(self, x):
        x = self.body(self.stem(x))
        return self.policy(x).flatten(1), self.value(x).squeeze(1)


def load_net(path, device) -> Net:
    ck = torch.load(path, map_location=device, weights_only=True)
    net = Net(**ck["cfg"]).to(device)
    net.load_state_dict(ck["model"])
    return net.eval()


def terminal_value(board: chess.Board):
    """Result from the perspective of the side to move, or None while the game is still on."""
    if not any(board.generate_legal_moves()):
        return -1.0 if board.is_check() else 0.0          # checkmate or stalemate
    if board.is_insufficient_material() or board.halfmove_clock >= 100 or board.is_repetition(3):
        return 0.0
    return None


class Node:
    __slots__ = ("prior", "visits", "total", "children")

    def __init__(self, prior):
        self.prior, self.visits, self.total, self.children = prior, 0, 0.0, {}


def select(node: Node, c_puct=1.5):
    scale = c_puct * math.sqrt(node.visits + 1)

    def score(item):
        ch = item[1]
        q = -ch.total / ch.visits if ch.visits else 0.0    # the child's value is the opponent's
        return q + scale * ch.prior / (1 + ch.visits)

    return max(node.children.items(), key=score)


@torch.no_grad()
def search(net, boards, roots, sims, device, noise=True):
    """MCTS for many games at once: the network evaluates positions in batches (faster on a GPU)."""
    def evaluate(items):
        """items: list of (node, position); expands the nodes and returns their values."""
        x = to_tensor(np.stack([encode(b) for _, b in items]), device)
        logits, values = net(x)
        logits, values = logits.cpu().numpy(), values.cpu().numpy()
        for (node, board), lg in zip(items, logits):
            moves = list(board.legal_moves)                # legal moves only
            p = lg[[move_index(m, board.turn) for m in moves]]
            p = np.exp(p - p.max())
            p /= p.sum()
            node.children = {m: Node(float(pr)) for m, pr in zip(moves, p)}
        return values

    fresh = [(r, b) for r, b in zip(roots, boards) if not r.children]
    if fresh:
        evaluate(fresh)
    if noise:                                              # randomness = discovering new moves
        for root in roots:
            d = np.random.dirichlet([0.3] * len(root.children))
            for ch, n in zip(root.children.values(), d):
                ch.prior = 0.75 * ch.prior + 0.25 * float(n)

    for _ in range(sims):
        pending = []                                       # (path, leaf, copy of the position)
        for board, root in zip(boards, roots):
            node, path, depth = root, [root], 0
            while node.children:
                move, node = select(node)
                board.push(move)
                path.append(node)
                depth += 1
            value = terminal_value(board)
            if value is None:
                pending.append((path, node, board.copy(stack=8)))
            else:
                backup(path, value)
            for _ in range(depth):
                board.pop()
        if pending:
            values = evaluate([(n, b) for _, n, b in pending])
            for (path, _, _), v in zip(pending, values):
                backup(path, float(v))


def backup(path, value):
    for node in reversed(path):
        node.visits += 1
        node.total += value
        value = -value
