"""Zasady (python-chess), kodowanie pozycji, sieć neuronowa i przeszukiwanie MCTS."""
import copy
import math

import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval

N_PLANES = 19          # warstwy wejściowe sieci
N_MOVES = 73 * 64      # kodowanie ruchów jak w AlphaZero

DIRS = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]
KNIGHT = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]


def _plane(a: int, b: int, promotion) -> int:
    dx = chess.square_file(b) - chess.square_file(a)
    dy = chess.square_rank(b) - chess.square_rank(a)
    if promotion and promotion != chess.QUEEN:
        return 64 + [chess.KNIGHT, chess.BISHOP, chess.ROOK].index(promotion) * 3 + (dx + 1)
    if (dx, dy) in KNIGHT:
        return 56 + KNIGHT.index((dx, dy))
    dist = max(abs(dx), abs(dy))
    return DIRS.index((dx // dist, dy // dist)) * 7 + dist - 1


def _build_table():
    """Numery wszystkich ruchow liczone raz, przy starcie (potem sam odczyt)."""
    table = {}
    for a in range(64):
        for b in range(64):
            dx = abs(chess.square_file(a) - chess.square_file(b))
            dy = abs(chess.square_rank(a) - chess.square_rank(b))
            if a == b or not (dx == 0 or dy == 0 or dx == dy or {dx, dy} == {1, 2}):
                continue
            table[a, b, None] = _plane(a, b, None) * 64 + a
            if dx <= 1 and dy == 1:
                for p in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
                    table[a, b, p] = _plane(a, b, p) * 64 + a
    return table


MOVE_TABLE = _build_table()


def move_index(move: chess.Move, turn: chess.Color) -> int:
    """Numer ruchu z perspektywy strony bedacej na posunieciu."""
    a, b = move.from_square, move.to_square
    if turn == chess.BLACK:                       # ^56 = odbicie planszy w pionie
        a, b = a ^ 56, b ^ 56
    return MOVE_TABLE[a, b, move.promotion]


def encode(board: chess.Board) -> np.ndarray:
    """Pozycja -> tablica 19x8x8 (uint8), zawsze z perspektywy gracza na ruchu."""
    us = board.turn
    mine, theirs = board.occupied_co[us], board.occupied_co[not us]
    kinds = (board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings)
    bits = np.array([k & side for side in (mine, theirs) for k in kinds], dtype="<u8")
    if us == chess.BLACK:
        bits.byteswap(inplace=True)               # odbicie 12 bitboardow naraz
    x = np.zeros((N_PLANES, 8, 8), dtype=np.uint8)
    x[:12] = np.unpackbits(bits.view(np.uint8), bitorder="little").reshape(12, 8, 8)
    for i, color in enumerate((us, not us)):
        if board.has_kingside_castling_rights(color):
            x[12 + 2 * i] = 1
        if board.has_queenside_castling_rights(color):
            x[13 + 2 * i] = 1
    if board.ep_square is not None:
        sq = board.ep_square if us == chess.WHITE else board.ep_square ^ 56
        x[16, sq // 8, sq % 8] = 1
    x[17] = min(board.halfmove_clock, 100)        # regula 50 posuniec
    if board.is_repetition(2):                    # pozycja sie powtorzyla
        x[18] = 1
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
    """Dwie glowy: ktore ruchy sa obiecujace i kto wygrywa.

    Glowa oceny rozni sie od starego kodu: normalizacja i LeakyReLU zamiast ReLU,
    zeby neurony nie mogly zgasnac na stale (stary blad: ta sama ocena kazdej pozycji).
    Dropout utrudnia zapamietywanie pojedynczych partii."""
    def __init__(self, channels=64, blocks=6):
        super().__init__()
        self.cfg = {"channels": channels, "blocks": blocks}
        self.stem = nn.Sequential(nn.Conv2d(N_PLANES, channels, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(channels), nn.ReLU())
        self.body = nn.Sequential(*[Block(channels) for _ in range(blocks)])
        self.policy = nn.Conv2d(channels, 73, 1)
        self.value = nn.Sequential(nn.Conv2d(channels, 8, 1, bias=False), nn.BatchNorm2d(8),
                                   nn.LeakyReLU(0.1), nn.Flatten(), nn.Dropout(0.5),
                                   nn.Linear(512, 64),
                                   nn.LeakyReLU(0.1), nn.Linear(64, 1), nn.Tanh())

    def forward(self, x):
        x = self.body(self.stem(x))
        return self.policy(x).flatten(1), self.value(x).squeeze(1)


def load_net(path, device) -> Net:
    ck = torch.load(path, map_location=device, weights_only=True)
    net = Net(**ck["cfg"]).to(device)
    net.qnorm = ck.get("args", {}).get("qnorm", False)
    if "value.4.weight" in ck["model"]:                     # modele z pierwszej proby, bez dropoutu
        net.value = nn.Sequential(*[m for m in net.value if not isinstance(m, nn.Dropout)])
    net.load_state_dict(ck["model"])
    return net.eval()


def fused(net: Net) -> Net:
    """Kopia sieci tylko do grania: BatchNorm wtopiony w konwolucje (mniej obliczen)."""
    net = copy.deepcopy(net).eval()
    net.stem = nn.Sequential(fuse_conv_bn_eval(net.stem[0], net.stem[1]), nn.ReLU())
    for block in net.body:
        block.c1, block.b1 = fuse_conv_bn_eval(block.c1, block.b1), nn.Identity()
        block.c2, block.b2 = fuse_conv_bn_eval(block.c2, block.b2), nn.Identity()
    return net


def terminal_value(board: chess.Board, moves=None):
    """Wynik z perspektywy gracza na ruchu albo None, gdy partia trwa."""
    if moves is None:
        moves = list(board.generate_legal_moves())
    if not moves:
        return -1.0 if board.is_check() else 0.0          # mat albo pat
    if board.halfmove_clock >= 100 or board.is_insufficient_material() or board.is_repetition(3):
        return 0.0
    return None


class Node:
    """Statystyki ruchow trzymane w listach; dziecko powstaje dopiero, gdy ktos je odwiedzi."""
    __slots__ = ("visits", "moves", "P", "N", "W", "kids")

    def __init__(self):
        self.visits, self.moves, self.P, self.N, self.W, self.kids = 0, None, None, None, None, None

    def expand(self, moves, priors):
        n = len(moves)
        self.moves, self.P, self.N, self.W, self.kids = moves, priors, [0] * n, [0.0] * n, [None] * n

    def child(self, i):
        node = self.kids[i]
        if node is None:
            node = self.kids[i] = Node()
        return node

    def select(self, c_puct=1.5, q_scale=1.0):
        # q_scale: najwieksza ocena w drzewie; dzielenie przez nia = mnozenie czesci P przez nia
        scale = c_puct * q_scale * math.sqrt(self.visits + 1)
        best, best_score, i = 0, -1e9, 0
        for p, n, w in zip(self.P, self.N, self.W):
            score = scale * p / (1 + n) - w / n if n else scale * p
            if score > best_score:
                best, best_score = i, score
            i += 1
        return best

    def best(self):
        return self.moves[self.N.index(max(self.N))]


def _evaluate(net, items, device, cache):
    """items: (planes, turn, moves). Zwraca (priorytety, ocena); powtorki bierze z pamieci."""
    keys = [p.tobytes() for p, _, _ in items]
    out = [cache.get(k) for k in keys]
    miss = [i for i, o in enumerate(out) if o is None]
    if miss:
        logits, values = net(to_tensor(np.stack([items[i][0] for i in miss]), device))
        logits, values = logits.cpu().numpy(), values.cpu().tolist()
        for row, i in enumerate(miss):
            _, turn, moves = items[i]
            p = logits[row][[move_index(m, turn) for m in moves]]
            p = np.exp(p - p.max())
            p /= p.sum()
            out[i] = cache[keys[i]] = (p.tolist(), values[row])
    return out


@torch.inference_mode()
def search(net, boards, roots, sims, device, noise=True, cache=None):
    """MCTS dla wielu partii naraz: siec ocenia pozycje w paczkach."""
    cache = {} if cache is None else cache
    fresh = [(r, b) for r, b in zip(roots, boards) if r.moves is None]
    if fresh:
        items = [(encode(b), b.turn, list(b.legal_moves)) for _, b in fresh]
        for (root, _), it, (priors, _v) in zip(fresh, items, _evaluate(net, items, device, cache)):
            root.expand(it[2], list(priors))
    if noise:                                              # losowosc = odkrywanie nowych ruchow
        for root in roots:
            d = np.random.dirichlet([0.3] * len(root.moves)).tolist()
            root.P = [0.75 * p + 0.25 * n for p, n in zip(root.P, d)]

    qnorm = getattr(net, "qnorm", False)
    scales = [max([0.02] + [abs(w / n) for w, n in zip(r.W, r.N) if n]) if qnorm else 1.0 for r in roots]
    depths = []                                            # dlugosc sciezki kazdej symulacji
    for _ in range(sims):
        pending, items = [], []
        for k, (board, root) in enumerate(zip(boards, roots)):
            node, path, depth = root, [], 0
            while node.moves is not None:
                i = node.select(q_scale=scales[k])
                path.append((node, i))
                board.push(node.moves[i])
                node = node.child(i)
                depth += 1
            depths.append(depth)
            moves = list(board.generate_legal_moves())
            value = terminal_value(board, moves)
            if value is None:       # kodujemy od razu, z pelna historia partii
                pending.append((path, node, moves, k))
                items.append((encode(board), board.turn, moves))
            else:
                top = backup(path, node, value)
                if qnorm:
                    scales[k] = max(scales[k], top)
            for _ in range(depth):
                board.pop()
        if items:
            for (path, node, moves, k), (priors, value) in zip(pending, _evaluate(net, items, device, cache)):
                node.expand(moves, list(priors))
                top = backup(path, node, value)
                if qnorm:
                    scales[k] = max(scales[k], top)
    return depths


def pv_length(root):
    """Dlugosc glownego wariantu: idziemy zawsze najczesciej odwiedzanym ruchem."""
    node, n = root, 0
    while node is not None and node.moves and sum(node.N):
        node = node.kids[node.N.index(max(node.N))]
        n += 1
    return n


def backup(path, leaf, value):
    """Zwraca najwieksza co do modulu ocene ruchu na sciezce."""
    leaf.visits += 1
    top = 0.0
    for node, i in reversed(path):
        node.N[i] += 1
        node.W[i] += value          # ocena z perspektywy przeciwnika wzgledem `node`
        node.visits += 1
        top = max(top, abs(node.W[i] / node.N[i]))
        value = -value
    return top
