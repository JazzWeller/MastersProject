"""The bots a player can meet, weakest first, and how to build each one.

Their Elos are measured on the website's decks (real decks of similar SAS, `dealing.py`) by `webtools/calibrate.py` (bot_ratings.json; HeuristicBot = 0).
`mistakes` bots are HeuristicBot playing a random legal move that often. The network bots all use the
m11-v1 network (the best generalist on random decks): `policy` plays its first instinct, `search` adds
a within-turn search with that many simulations per decision.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from typing import Dict, List, Optional

from . import paths

RUN = "m11-v1"  # results/m11/m11-v1


@dataclass(frozen=True)
class BotSpec:
    key: str
    name: str  # shown to players
    blurb: str
    kind: str  # random | heuristic | policy | search
    mistakes: float = 0.0
    sims: int = 0

    @property
    def uses_network(self) -> bool:
        return self.kind in ("policy", "search")


ROSTER: List[BotSpec] = [
    BotSpec("random", "Pebble", "plays random moves", "random"),
    BotSpec("mix75", "Acorn", "plays mostly random moves", "heuristic", mistakes=0.75),
    BotSpec("mix50", "Sprout", "plays half its moves at random", "heuristic", mistakes=0.50),
    BotSpec("mix25", "Scout", "makes a lot of mistakes", "heuristic", mistakes=0.25),
    BotSpec("heuristic", "Guard", "follows simple rules", "heuristic"),
    BotSpec("policy", "Sage", "a trained network playing on instinct", "policy"),
    BotSpec("search10", "Seer", "a trained network that looks ahead a little", "search", sims=10),
    BotSpec("search30", "Oracle", "a trained network that looks ahead more", "search", sims=30),
    BotSpec("search100", "Archon", "a trained network that looks ahead a lot", "search", sims=100),
    BotSpec("search300", "Titan", "a trained network that thinks very hard", "search", sims=300),
]
BY_KEY: Dict[str, BotSpec] = {b.key: b for b in ROSTER}
WEAKEST = ROSTER[0].key


class _MistakeBot:
    """HeuristicBot that plays a uniformly random legal move with probability `p`."""

    def __init__(self, p: float, seed: int):
        from bots.heuristic_bot import HeuristicBot
        from bots.random_bot import RandomBot

        self.p, self.rng = p, random.Random(seed)
        self.good, self.bad = HeuristicBot(seed=seed), RandomBot(seed=seed + 1)

    def decide(self, view, decision, budget=None, capability=None):
        bot = self.bad if self.rng.random() < self.p else self.good
        return bot.decide(view, decision)


class Bot:
    """A bot seated in one game. `choose(game, pid)` answers the pending decision."""

    def __init__(self, spec: BotSpec, seed: int, client=None):
        from keyforge.enums import PrivilegeLevel, Resample

        self.spec = spec
        self.privilege = PrivilegeLevel.SEARCH if spec.kind == "search" else PrivilegeLevel.OBSERVATION
        if spec.kind == "random":
            from bots.random_bot import RandomBot

            self.inner = RandomBot(seed=seed)
        elif spec.kind == "heuristic":
            from bots.heuristic_bot import HeuristicBot

            self.inner = _MistakeBot(spec.mistakes, seed) if spec.mistakes else HeuristicBot(seed=seed)
        elif spec.kind == "policy":
            from agent.agents.net_agent import NetAgent

            self.inner = NetAgent(client, mode="policy", seed=seed)
        else:
            from agent.agents.search_agent import SearchAgent
            from agent.search.core import SearchSettings

            settings = SearchSettings(simulations=spec.sims, resample=Resample.ALL, determinization="chance_exact", reuse=False)
            self.inner = SearchAgent("within_turn", leaf="student", client=client, settings=settings, seed=seed)

    def choose(self, game, pid: int):
        from keyforge.capabilities import make_capability

        return self.inner.decide(game.view_for(pid), game.pending_decision, None, make_capability(self.privilege, game, pid))


class CountingClient:
    """An inference client that counts the positions it evaluated (a game's share of the network's load)."""

    def __init__(self, port: int, authkey: bytes):
        from bots.inference_client import RemoteInferenceClient

        self._inner = RemoteInferenceClient(("127.0.0.1", port), authkey)
        self.evaluations = 0

    def predict_many(self, observations):
        self.evaluations += len(observations)
        return self._inner.predict_many(observations)

    def predict(self, observation):
        return self.predict_many([observation])[0]


def load_ratings(path: Optional[str] = None) -> Dict[str, float]:
    with open(path or paths.RATINGS_PATH, encoding="utf-8") as f:
        return {r["key"]: r["elo"] for r in json.load(f)["bots"]}
