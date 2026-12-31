"""Jeden przebieg badania: czyste samouczenie przez ustalony czas procesora, na jednym rdzeniu.

Gra i nauka dziela ten sam budzet. Liczba krokow uczenia zalezy od liczby nowych pozycji
(--reuse: ile razy srednio wraca kazda pozycja), wiec warianty roznia sie tylko --sims.
Zadnych danych od ludzi ani od Stockfisha. Jedyna wiedza spoza zasad: po --max-plies
polruchach partie rozstrzyga przewaga co najmniej 3 punktow materialu.
"""
import argparse
import json
import os
import random
import time
from collections import deque
from pathlib import Path

import chess
import numpy as np
import torch
import torch.nn.functional as F

from engine import (N_MOVES, Net, Node, encode, fused, move_index, pv_length, search,
                    terminal_value, to_tensor)

VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
DEAD_STD = 0.005       # ponizej tego rozrzutu ocena praktycznie nie odroznia pozycji


def material(board):
    return sum(VALUES.get(p.piece_type, 0) * (1 if p.color else -1)
               for p in board.piece_map().values())


def white_result(board):
    """(wynik dla bialych, czy rozstrzygnal material)"""
    v = terminal_value(board)
    if v is not None:
        return (v if board.turn == chess.WHITE else -v), False
    diff = material(board)
    return (float(np.sign(diff)) if abs(diff) >= 3 else 0.0), True


def probe_positions(n=256, seed=12345):
    """Staly zestaw pozycji z losowych partii: na nim sprawdzamy, czy ocena zyje."""
    rng, out = random.Random(seed), []
    while len(out) < n:
        b = chess.Board()
        for _ in range(rng.randint(6, 80)):
            moves = list(b.legal_moves)
            if not moves:
                break
            b.push(rng.choice(moves))
        if terminal_value(b) is None:
            out.append(b)
    return out


@torch.inference_mode()
def value_health(net, planes, signs):
    """Rozrzut oceny i jej zgodnosc z przewaga materialu (z perspektywy gracza na ruchu)."""
    net.eval()
    v = net(planes)[1].numpy()
    corr = float(np.corrcoef(v, signs)[0, 1]) if v.std() > 1e-9 else 0.0
    return float(v.std()), corr


def value_targets(z, turns, gamma):
    """Wynik partii oczami gracza na ruchu, mnozony przez gamma za kazdy polruch do konca.
    Wczesne pozycje malo mowia o wyniku, wiec siec nie uczy sie ich na pamiec."""
    n = len(turns)
    return [(z if t else -z) * gamma ** (n - 1 - i) for i, t in enumerate(turns)]


class Game:
    def __init__(self):
        self.board, self.root, self.history = chess.Board(), Node(), []


def play_step(net, games, args, cache, rng):
    """Jeden ruch w kazdej partii. Zwraca zakonczone partie i statystyki glebokosci."""
    boards, roots = [g.board for g in games], [g.root for g in games]
    depths = search(net, boards, roots, args.sims, "cpu", cache=cache)
    pvs, done = [pv_length(r) for r in roots], []
    for i, g in enumerate(games):
        root = g.root
        visits = np.array(root.N, dtype=np.float64)
        probs = visits / visits.sum()
        idx = np.array([move_index(m, g.board.turn) for m in root.moves], dtype=np.int16)
        g.history.append((encode(g.board), idx, probs.astype(np.float32), g.board.turn))
        k = int(rng.choice(len(probs), p=probs)) if g.board.ply() < 30 else int(visits.argmax())
        g.board.push(root.moves[k])
        g.root = root.child(k)
        if terminal_value(g.board) is None and g.board.ply() < args.max_plies:
            continue
        z, by_material = white_result(g.board)
        targets = value_targets(z, [h[3] for h in g.history], args.gamma)
        samples = [(h[0], h[1], h[2], v) for h, v in zip(g.history, targets)]
        raw = np.array([z if h[3] == chess.WHITE else -z for h in g.history])
        done.append((samples, z, by_material, raw))
        games[i] = Game()
    return done, depths, pvs


@torch.inference_mode()
def predict(net, samples):
    """Ocena pozycji z partii, ktorych siec jeszcze nie widziala w nauce."""
    net.eval()
    return net(to_tensor(np.stack([s[0] for s in samples]), "cpu"))[1].numpy()


def skill(errors):
    """1 - blad/wariancja na ostatnich nowych partiach: 0 = nic nie wie, <0 = gorzej niz stala."""
    if len(errors) < 5:
        return None
    v, z = (np.concatenate(a) for a in zip(*errors))
    return float(1 - ((v - z) ** 2).mean() / z.var()) if z.var() > 1e-6 else None


def learn_step(net, opt, data, batch, rng, value_weight=1.0):
    net.train()
    sample = [data[i] for i in rng.integers(0, len(data), size=batch)]
    x = to_tensor(np.stack([s[0] for s in sample]), "cpu")
    pi = np.zeros((batch, N_MOVES), dtype=np.float32)
    for row, (_, idx, probs, _) in enumerate(sample):
        pi[row, idx] = probs
    z = torch.tensor([s[3] for s in sample], dtype=torch.float32)
    logits, value = net(x)
    lp = -(torch.from_numpy(pi) * F.log_softmax(logits, 1)).sum(1).mean()
    lv = F.mse_loss(value, z)
    opt.zero_grad()
    (lp + value_weight * lv).backward()
    opt.step()
    return lp.item(), lv.item()


def write_state(path, **state):
    """Zapis przez plik tymczasowy: przerwanie w trakcie nie uszkodzi poprzedniego stanu."""
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def save(net, args, meta, path):
    torch.save({"model": net.state_dict(), "cfg": net.cfg, "args": vars(args), "meta": meta}, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sims", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--cpu-seconds", type=float, required=True)
    ap.add_argument("--start", help="model startowy (domyslnie siec losowa)")
    ap.add_argument("--games", type=int, default=8)
    ap.add_argument("--reuse", type=float, default=4)
    ap.add_argument("--gamma", type=float, default=0.98, help="oslabienie wyniku za polruch do konca")
    ap.add_argument("--qnorm", type=int, default=1, help="1: oceny w drzewie dzielone przez najwieksza z nich")
    ap.add_argument("--value-weight", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--buffer", type=int, default=50_000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-plies", type=int, default=200)
    ap.add_argument("--channels", type=int, default=32)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--checkpoints", type=int, default=4, help="zapisy w rownych odstepach czasu")
    ap.add_argument("--save-every", type=float, default=600, help="co ile sekund procesora zapis do wznowienia")
    args = ap.parse_args()

    torch.set_num_threads(1)
    out = Path(args.out)
    state_path = out / "state.pt"
    if (out / "summary.json").exists():               # nigdy nie nadpisuj skonczonego przebiegu
        print("Ten przebieg jest juz skonczony:", out)
        return
    out.mkdir(parents=True, exist_ok=True)
    # plik tworzony wylacznie przez ten program
    st = torch.load(state_path, map_location="cpu", weights_only=False) if state_path.exists() else None
    if st:
        for key in ("sims", "seed", "cpu_seconds", "reuse", "value_weight", "gamma", "qnorm", "lr", "batch", "games"):
            assert st["args"][key] == vars(args)[key], f"inne ustawienie {key} niz przed przerwa"
    resumes = st["resumes"] + 1 if st else 0
    seed = args.seed + 1_000_003 * resumes            # po przerwie nowy, ale powtarzalny ciag losowy
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    if args.start:
        ck = torch.load(args.start, map_location="cpu", weights_only=True)
        net = Net(**ck["cfg"]); net.load_state_dict(ck["model"])
    else:
        net = Net(args.channels, args.blocks)
    net.qnorm = bool(args.qnorm)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)

    probe = probe_positions()
    planes = to_tensor(np.stack([encode(b) for b in probe]), "cpu")
    signs = np.array([np.sign(material(b)) * (1 if b.turn else -1) for b in probe])

    buffer, games, cache = deque(maxlen=args.buffer), [Game() for _ in range(args.games)], {}
    play_net = fused(net)
    log_path = out / "log.jsonl"
    if not st:
        save(net, args, {"cpu": 0, "positions": 0}, out / "ck_0.pt")
        log = open(log_path, "w")
    t0 = time.process_time()
    positions = moves = finished = draws = by_mat = steps = 0
    owed = t_learn = 0.0
    depth_sum = depth_n = pv_sum = pv_n = 0
    next_ck, dead_ever = 1, False
    fresh, recent = deque(maxlen=40), deque(maxlen=40)   # ostatnie partie: trafnosc oceny, remisy

    if st:                       # partie w toku przepadaja, reszta wraca do ostatniego zapisu
        net.load_state_dict(st["net"]); opt.load_state_dict(st["opt"]); play_net = fused(net)
        buffer.extend(st["buffer"]); fresh.extend(st["fresh"]); recent.extend(st["recent"])
        (positions, moves, finished, draws, by_mat, steps, owed, t_learn,
         depth_sum, depth_n, pv_sum, pv_n, next_ck, dead_ever) = st["counters"]
        t0 -= st["cpu"]
        kept = [l for l in open(log_path) if l.endswith("\n") and json.loads(l)["cpu"] <= st["cpu"] + 0.1]
        log = open(log_path, "w"); log.writelines(kept); log.flush()
        print(f"Wznowienie {resumes}: od {st['cpu']:.0f} s", flush=True)

    def elapsed():
        return time.process_time() - t0

    last_save = elapsed()

    while elapsed() < args.cpu_seconds:
        done, depths, pvs = play_step(play_net, games, args, cache, rng)
        moves += len(games)
        depth_sum += sum(depths); depth_n += len(depths); pv_sum += sum(pvs); pv_n += len(pvs)
        if len(cache) > 50_000:
            cache.clear()
        if done:
            for samples, z, mat, raw in done:
                fresh.append((predict(net, samples), raw))
                recent.append(z == 0)
                buffer.extend(samples)
                positions += len(samples); finished += 1
                draws += z == 0; by_mat += mat
                owed += len(samples) * args.reuse / args.batch
            t, data, lp, lv, n = time.process_time(), list(buffer), 0.0, 0.0, 0
            while owed >= 1 and elapsed() < args.cpu_seconds:
                a, b = learn_step(net, opt, data, args.batch, rng, args.value_weight)
                lp += a; lv += b; n += 1; owed -= 1
            steps += n
            t_learn += time.process_time() - t
            play_net = fused(net)
            cache.clear()
            std, corr = value_health(net, planes, signs)
            dead = steps >= 50 and std < DEAD_STD       # siec przed nauka jeszcze nic nie rozroznia
            dead_ever |= dead
            log.write(json.dumps(dict(
                cpu=round(elapsed(), 1), games=finished, positions=positions, moves=moves, steps=steps,
                draws=draws, by_material=by_mat, learn_s=round(t_learn, 1),
                loss_policy=round(lp / n, 4) if n else None, loss_value=round(lv / n, 4) if n else None,
                value_std=round(std, 4), value_material_corr=round(corr, 3), value_dead=bool(dead),
                value_skill=skill(fresh), recent_draws=round(sum(recent) / len(recent), 2),
                leaf_depth=round(depth_sum / depth_n, 2), pv=round(pv_sum / pv_n, 2))) + "\n")
            log.flush()
        while next_ck < args.checkpoints and elapsed() >= args.cpu_seconds * next_ck / args.checkpoints:
            save(net, args, {"cpu": elapsed(), "positions": positions}, out / f"ck_{next_ck}.pt")
            next_ck += 1
        if elapsed() - last_save >= args.save_every:
            write_state(state_path, args=vars(args), resumes=resumes, cpu=elapsed(), net=net.state_dict(),
                        opt=opt.state_dict(), buffer=list(buffer), fresh=list(fresh), recent=list(recent),
                        counters=(positions, moves, finished, draws, by_mat, steps, owed, t_learn,
                                  depth_sum, depth_n, pv_sum, pv_n, next_ck, dead_ever))
            last_save = elapsed()
    std, corr = value_health(net, planes, signs)
    meta = dict(sims=args.sims, seed=args.seed, cpu=round(elapsed(), 1), games=finished,
                resumes=resumes, positions=positions, moves=moves, total_sims=moves * args.sims, steps=steps,
                draws=draws, by_material=by_mat, learn_s=round(t_learn, 1),
                value_std=round(std, 4), value_material_corr=round(corr, 3),
                value_skill=skill(fresh),
                recent_draws=round(sum(recent) / max(1, len(recent)), 2),
                value_dead_end=bool(steps >= 50 and std < DEAD_STD), value_dead_ever=bool(dead_ever),
                leaf_depth=round(depth_sum / max(1, depth_n), 2), pv=round(pv_sum / max(1, pv_n), 2))
    save(net, args, meta, out / f"ck_{args.checkpoints}.pt")
    log.close()
    (out / "summary.json").write_text(json.dumps(meta))
    state_path.unlink(missing_ok=True)
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
