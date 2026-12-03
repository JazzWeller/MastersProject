"""A player's Elo as a probability curve, and the choice of the next bot.

The curve lives on a grid of Elos. It starts wide around a guess for the player's self-declared level, and each
rated game sharpens it (Bayes' rule with the usual Elo win chance). The next bot is the one whose result is expected
to tell us most (the largest expected drop in the curve's entropy), so the estimate tightens as fast as possible.
A little spread is added per game because people improve.

Scale: HeuristicBot = 0 internally; players see it plus 1500.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import numpy as np

SHOWN_OFFSET = 1500
LEVELS: Dict[str, Tuple[float, float]] = {  # self-declared level -> (mean, sd) of the starting guess
    "beginner": (-250.0, 300.0),
    "intermediate": (0.0, 300.0),
    "advanced": (250.0, 300.0),
}
DRIFT_SD = 15.0  # per game: how much a player's true strength may move
GRID = np.arange(-1600.0, 1601.0, 5.0)


def win_chance(theta, elo: float):
    return 1 / (1 + 10 ** ((elo - theta) / 400))


def _entropy(p) -> float:
    q = p[p > 0]
    return float(-(q * np.log(q)).sum())


_OFFSETS = np.arange(-60.0, 61.0, 5.0)
_DRIFT = np.exp(-0.5 * (_OFFSETS / DRIFT_SD) ** 2)
_DRIFT /= _DRIFT.sum()


class Rating:
    def __init__(self, level: str):
        mean, sd = LEVELS[level]
        self.p = np.exp(-0.5 * ((GRID - mean) / sd) ** 2)
        self.p /= self.p.sum()
        self.games = 0

    @classmethod
    def replay(cls, level: str, results: Iterable[Tuple[float, float]]) -> "Rating":
        """`results`: (bot's Elo, score 1 / 0.5 / 0), oldest first."""
        r = cls(level)
        for elo, score in results:
            r.update(elo, score)
        return r

    def update(self, elo: float, score: float) -> None:
        w = win_chance(GRID, elo)
        like = w**score * (1 - w) ** (1 - score)  # a draw counts as half of each
        p = np.convolve(self.p, _DRIFT, mode="same") * like
        self.p = p / p.sum()
        self.games += 1

    @property
    def elo(self) -> float:
        return float((self.p * GRID).sum())

    @property
    def sd(self) -> float:
        return float(np.sqrt((self.p * (GRID - self.elo) ** 2).sum()))

    @property
    def shown(self) -> int:
        return round(self.elo + SHOWN_OFFSET)

    def information(self, elo: float) -> float:
        """Expected entropy drop from one game against a bot of this Elo."""
        w = win_chance(GRID, elo)
        out = _entropy(self.p)
        for like in (w, 1 - w):
            joint = self.p * like
            m = joint.sum()
            if m > 1e-12:
                out -= m * _entropy(joint / m)
        return out

    def best_opponent(self, bots: Dict[str, float]) -> str:
        return max(bots, key=lambda k: (self.information(bots[k]), k))

    def summary(self) -> dict:
        return {"elo": self.shown, "plus_minus": round(1.96 * self.sd), "games": self.games}
