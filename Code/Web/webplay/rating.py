"""A player's Elo as a probability curve, and the choice of the next bot.

The curve lives on a grid of Elos. It starts wide around a guess for the player's self-declared level, and each
rated game sharpens it (Bayes' rule). The next bot is the one whose result is expected to tell us most (the
largest expected drop in the curve's entropy), so the estimate tightens as fast as possible. A little spread is
added per game because people improve.

Only wins and losses count, never how big a win was: margins depend on play style as well as strength.

Random decks decide a lot of games, so rated games come in pairs: a rematch against the same bot with the two
decks swapped. The model (deck_model.json, from webtools/fit_decks.py) is

    P(win) = 1 / (1 + exp(-(beta * (Elo - bot's Elo) + s * z)))

with z ~ N(0, 1) the deck pair's lean, sign flipped in the rematch. Averaged over z this is the usual Elo curve;
in a pair the deck luck largely cancels, so a pair tells more than two unrelated games. A pair left at one game
counts as one game.

Scale: HeuristicBot = 0, as in the report.
"""

from __future__ import annotations

import json
import os
from typing import Dict, Iterable, List, Sequence

import numpy as np

from . import paths

LEVELS: Dict[str, tuple] = {  # self-declared level -> (mean, sd) of the starting guess
    "beginner": (-250.0, 300.0),
    "intermediate": (0.0, 300.0),
    "advanced": (250.0, 300.0),
}
DRIFT_SD = 5.0  # per game: how much a player's true strength may move
GRID = np.arange(-1600.0, 1601.0, 5.0)

with open(os.path.join(paths.WEB_DIR, "deck_model.json"), encoding="utf-8") as _f:
    _MODEL = json.load(_f)
BETA, DECK_S = float(_MODEL["beta"]), float(_MODEL["s"])
_Z, _W = np.polynomial.hermite_e.hermegauss(24)
_W = _W / _W.sum()

_OFFSETS = np.arange(-30.0, 31.0, 5.0)
_DRIFT = np.exp(-0.5 * (_OFFSETS / DRIFT_SD) ** 2)
_DRIFT /= _DRIFT.sum()


def _p_win(theta, elo: float, lean: float):
    """(..., z) win chances; lean = +1 for a pair's first game, -1 for the rematch with the decks swapped."""
    return 1 / (1 + np.exp(-(BETA * (np.asarray(theta, dtype=float)[..., None] - elo) + lean * DECK_S * _Z)))


def win_chance(theta, elo: float):
    """Averaged over deck pairs: the Elo curve."""
    return _p_win(theta, elo, 1.0) @ _W


def _like(p, score: float):
    return p**score * (1 - p) ** (1 - score)  # a draw counts as half of each


def _entropy(p) -> float:
    q = p[p > 0]
    return float(-(q * np.log(q)).sum())


def _as_game(x) -> dict:
    if isinstance(x, (tuple, list)):
        return {"bot_elo": x[0], "score": x[1], "pair": None, "swapped": False}
    return x


class Rating:
    def __init__(self, level: str):
        mean, sd = LEVELS[level]
        self.p = np.exp(-0.5 * ((GRID - mean) / sd) ** 2)
        self.p /= self.p.sum()
        self.games = 0

    @classmethod
    def replay(cls, level: str, results: Iterable) -> "Rating":
        """`results`, oldest first: (bot's Elo, score) tuples, or dicts with bot_elo, score, pair (an id a game shares
        with its rematch, or None) and swapped (True for the rematch)."""
        r = cls(level)
        group: List[dict] = []
        for g in map(_as_game, results):
            if group and not (g.get("swapped") and g.get("pair") is not None and g["pair"] == group[0].get("pair")):
                r._apply(group)  # a pair that never got its rematch
                group = []
            group.append(g)
            if g.get("pair") is None or g.get("swapped"):
                r._apply(group)
                group = []
        if group:
            r._apply(group)
        return r

    def update(self, elo: float, score: float) -> None:
        """One game on its own."""
        self._apply([{"bot_elo": elo, "score": score}])

    def _apply(self, games: Sequence[dict]) -> None:
        """A pair's two games together (they share the deck luck), or one game."""
        p = self.p
        joint = np.ones((len(GRID), len(_Z)))
        for g in games:
            p = np.convolve(p, _DRIFT, mode="same")
            joint = joint * _like(_p_win(GRID, g["bot_elo"], -1.0 if g.get("swapped") else 1.0), g["score"])
        p = p * (joint @ _W)
        self.p = p / p.sum()
        self.games += len(games)

    @property
    def elo(self) -> float:
        return float((self.p * GRID).sum())

    @property
    def sd(self) -> float:
        return float(np.sqrt((self.p * (GRID - self.elo) ** 2).sum()))

    @property
    def shown(self) -> int:
        return round(self.elo)

    def information(self, elo: float) -> float:
        """Expected entropy drop from a pair (a game and its rematch) against a bot of this Elo."""
        p1, p2 = _p_win(GRID, elo, 1.0), _p_win(GRID, elo, -1.0)
        out = _entropy(self.p)
        for a in (p1, 1 - p1):
            for b in (p2, 1 - p2):
                joint = self.p * ((a * b) @ _W)
                m = joint.sum()
                if m > 1e-12:
                    out -= m * _entropy(joint / m)
        return out

    def best_opponent(self, bots: Dict[str, float]) -> str:
        return max(bots, key=lambda k: (self.information(bots[k]), k))

    def summary(self) -> dict:
        return {"elo": self.shown, "plus_minus": round(1.96 * self.sd), "games": self.games}
