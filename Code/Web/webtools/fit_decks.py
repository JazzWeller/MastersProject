"""Fit how much a deck pair decides a game, from deck-swapped bot games; write deck_model.json.

    python -m webtools.fit_decks

Every unit in data/calibration.jsonl (calibrate.py) and data/margins.jsonl (margins.py) is one deck pair (webplay/dealing.py)
played twice with the decks swapped. Model, win/loss only:

    P(a wins) = 1 / (1 + exp(-(beta * (Elo gap) + s * z)))

where z ~ N(0, 1) is how much the pair favours deck A (the same z, sign flipped, in the swapped game). beta is
fitted too, so that averaged over z the curve is the bots' Elo curve. The rating uses (beta, s) to read a
rematch with swapped decks, where the deck luck cancels.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from webplay import paths  # noqa: E402
from webplay.roster import load_ratings  # noqa: E402

Z, W = np.polynomial.hermite_e.hermegauss(40)
W = W / W.sum()
OUT = os.path.join(paths.WEB_DIR, "deck_model.json")


def load_units():
    """(Elo gap, a's points over the two games): 0, 1 or 2; units with a draw are left out."""
    elo = load_ratings()
    out = []
    for name in ("calibration.jsonl", "margins.jsonl"):
        path = os.path.join(paths.DATA_DIR, name)
        if not os.path.exists(path):
            continue
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            pts = r["points"] if "points" in r else sum(g["score"] for g in r["games"])
            if pts in (0.0, 1.0, 2.0):
                out.append((elo[r["a"]] - elo[r["b"]], int(pts)))
    return out


def unit_probs(beta, s, gap):
    """P(a scores 0, 1, 2) over one deck-swapped pair."""
    p1 = 1 / (1 + np.exp(-(beta * gap + s * Z)))
    p2 = 1 / (1 + np.exp(-(beta * gap - s * Z)))
    return np.array([W @ ((1 - p1) * (1 - p2)), W @ (p1 * (1 - p2) + (1 - p1) * p2), W @ (p1 * p2)])


def main():
    units = load_units()
    gaps = np.array([g for g, _ in units])
    pts = np.array([p for _, p in units])
    ug = np.unique(gaps)

    def nll(x):
        beta, s = x[0], abs(x[1])
        tot = 0.0
        for g in ug:
            pr = unit_probs(beta, s, g)
            c = np.bincount(pts[gaps == g], minlength=3)
            tot -= (c * np.log(np.maximum(pr, 1e-300))).sum()
        return tot

    res = minimize(nll, np.array([np.log(10) / 400, 1.0]), method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-5})
    beta, s = float(res.x[0]), float(abs(res.x[1]))
    split = np.mean(pts == 1)
    print(f"{len(units)} units: beta {beta:.5f}/Elo, deck luck s {s:.3f} (split pairs {split:.3f})")
    for g in (0.0, 200.0, 400.0):
        marg = float(W @ (1 / (1 + np.exp(-(beta * g + s * Z)))))
        print(f"  gap {g:3.0f}: P(win) {marg:.3f}, Elo curve {1 / (1 + 10 ** (-g / 400)):.3f}")
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({"note": "webtools/fit_decks.py: win/loss of deck-swapped bot pairs", "units": len(units),
                   "beta": round(beta, 7), "s": round(s, 5)}, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
