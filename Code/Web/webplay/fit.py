"""Bradley-Terry ratings (Elo scale) by Newton's method, with a weak prior so one-sided pairings stay finite."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

SCALE = 400 / np.log(10)


def fit_ratings(keys: List[str], rows, anchor: str) -> Dict[str, Tuple[float, float]]:
    """`rows`: dicts with a, b, points (a's, out of 2). Returns key -> (elo, standard error), `anchor` at 0.
    A unit's two games share their decks, so the errors are widened by the measured unit-to-unit spread."""
    idx = {k: i for i, k in enumerate(keys)}
    tot = {}
    for r in rows:
        p, g = tot.get((idx[r["a"]], idx[r["b"]]), (0.0, 0))
        tot[(idx[r["a"]], idx[r["b"]])] = (p + r["points"], g + 2)
    n, th = len(keys), np.zeros(len(keys))
    free = [i for i in range(n) if keys[i] != anchor]
    prior = 1 / 8.0**2  # sd 8 in logits (~1400 Elo): only matters for a pairing nobody ever loses

    def grad_hess(th):
        grad, hess = -prior * th, -prior * np.eye(n)
        for (i, j), (p, g) in tot.items():
            e = 1 / (1 + np.exp(th[j] - th[i]))
            grad[i] += p - g * e
            grad[j] -= p - g * e
            v = g * e * (1 - e)
            hess[i, i] -= v
            hess[j, j] -= v
            hess[i, j] += v
            hess[j, i] += v
        return grad, hess

    for _ in range(200):
        grad, hess = grad_hess(th)
        step = np.linalg.solve(hess[np.ix_(free, free)], grad[free])
        step = np.clip(step, -1, 1)
        th[free] -= step
        if np.abs(step).max() < 1e-10:
            break
    bread = np.linalg.inv(-grad_hess(th)[1][np.ix_(free, free)])
    meat = prior * np.eye(len(free))
    pos = {i: k for k, i in enumerate(free)}
    for r in rows:
        i, j = idx[r["a"]], idx[r["b"]]
        u = r["points"] - 2 / (1 + np.exp(th[j] - th[i]))
        s = np.zeros(len(free))
        if i in pos:
            s[pos[i]] += u
        if j in pos:
            s[pos[j]] -= u
        meat += np.outer(s, s)
    cov = bread @ meat @ bread
    return {k: (float(th[i] * SCALE), float(np.sqrt(cov[pos[i], pos[i]]) * SCALE) if i in pos else 0.0) for k, i in idx.items()}
