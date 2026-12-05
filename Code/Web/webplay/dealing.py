"""The decks a game deals: two real decks of similar strength.

The decks are the 1,200 real Call of the Archons decks from Decks of KeyForge (`sim.decklists`, list `phase3`, both
splits: the web bots never trained on any of them). The first deck is drawn uniformly; the second uniformly from the
other decks whose SAS rating is within SAS_GAP of it. SAS ratings are whole numbers from 44 to 100, and every deck has
at least 5 such partners. The report measures about 8 Elo per SAS point between the decks, so a pair's known lean is
at most about 17 Elo, and the rematch with the decks swapped cancels it anyway.
"""

from __future__ import annotations

import bisect
import random
from typing import List, Tuple

from . import paths  # noqa: F401 -- puts Code/Non-GUI on the import path

LIST = "phase3"
SAS_GAP = 2
CREDIT = "Decks and SAS ratings from Decks of KeyForge"

_DECKS: List[Tuple[float, object]] = []  # (SAS, Deck), by SAS


def _decks():
    if not _DECKS:
        from sim.decklists import decklist, sas_of

        decks = decklist(LIST, "train") + decklist(LIST, "test")
        _DECKS.extend(sorted(((sas_of(LIST, d.name), d) for d in decks), key=lambda t: (t[0], t[1].name)))
    return _DECKS


def deal(rng: random.Random):
    """((deck, SAS), (deck, SAS)): two different real decks whose SAS ratings differ by at most SAS_GAP."""
    decks = _decks()
    sas = [s for s, _ in decks]
    i = rng.randrange(len(decks))
    lo, hi = bisect.bisect_left(sas, sas[i] - SAS_GAP), bisect.bisect_right(sas, sas[i] + SAS_GAP)
    j = rng.choice([k for k in range(lo, hi) if k != i])
    (s1, d1), (s2, d2) = decks[i], decks[j]
    return (d1, s1), (d2, s2)
