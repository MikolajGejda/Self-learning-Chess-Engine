"""Elo z meczow (model Bradleya-Terry'ego), punkt zerowy: siec losowa przed nauka.

python elo.py mecze.jsonl [mecze2.jsonl ...]
Przedzialy: bootstrap po parach partii z tym samym otwarciem. Opisuja tylko niepewnosc MECZOW,
nie roznice miedzy powtorzeniami nauki; te widac dopiero po porownaniu ziaren.
"""
import json
import sys

import numpy as np


def fit(players, rows, prior=0.5):
    """rows: (i, j, punkty_i, partie). Slaby prior (pol remisu z kazdym rywalem) trzyma skonczone Elo."""
    n = len(players)
    W, G = np.zeros((n, n)), np.zeros((n, n))
    for i, j, s, g in rows:
        W[i, j] += s + prior / 2; W[j, i] += g - s + prior / 2
        G[i, j] += g + prior; G[j, i] += g + prior
    r = np.zeros(n)
    for _ in range(3000):
        p = 1 / (1 + np.exp(r[None, :] - r[:, None]))
        grad = (W - G * p).sum(1)
        hess = (G * p * (1 - p)).sum(1)
        step = grad / np.maximum(hess, 1e-9)
        r += 0.5 * np.clip(step, -1, 1)
        r -= r.mean()
        if np.abs(step).max() < 1e-7:
            break
    return r * 400 / np.log(10)


def main():
    data = [json.loads(l) for f in sys.argv[1:] for l in open(f)]
    players = sorted({d[k] for d in data for k in "ab"})
    ix = {p: i for i, p in enumerate(players)}
    zero = next((i for i, p in enumerate(players) if p.endswith("ck_0.pt")), 0)

    def rate(rng=None):
        rows = []
        for d in data:
            pairs = np.array(d["score"]).reshape(-1, 2).sum(1)
            if rng is not None:
                pairs = pairs[rng.integers(0, len(pairs), len(pairs))]
            rows.append((ix[d["a"]], ix[d["b"]], pairs.sum(), 2 * len(pairs)))
        e = fit(players, rows)
        return e - e[zero]

    e, rng = rate(), np.random.default_rng(0)
    boot = np.array([rate(rng) for _ in range(200)])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    out = {p: [round(float(v[i])) for v in (e, lo, hi)] for p, i in ix.items()}
    for p, v in sorted(out.items(), key=lambda t: -t[1][0]):
        print(f"{p:60s} {v[0]:6d}  [{v[1]}, {v[2]}]")
    json.dump(out, open("elo.json", "w"), indent=1)


if __name__ == "__main__":
    main()
