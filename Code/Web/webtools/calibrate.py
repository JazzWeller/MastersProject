"""Measure every bot's Elo on the website's decks (webplay/dealing.py: real decks of similar SAS): a ladder of nearby pairings, fitted by Bradley-Terry.

    python -m webtools.calibrate --port 6150 [--games 200] [--workers 12]

Each unit is one fresh deal of two decks played twice with the decks swapped (first player alternating).
Finished units go to data/calibration.jsonl, so stopping and rerunning resumes. Writes bot_ratings.json.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from webplay import paths  # noqa: E402
from webplay.roster import BY_KEY, ROSTER, RUN, Bot, CountingClient  # noqa: E402

MAX_TURNS = 200
BASE_SEED = 7_000_000  # no overlap with the evaluation ladders' 3,000,000


def play_unit(task):
    """Both games of one deck pair; returns (a, b, unit, a's points, per-bot seconds and decisions)."""
    a, b, unit, port, authkey = task
    import random

    from keyforge.cards.decks import Deck

    from webplay.dealing import deal
    from keyforge.config import GameConfig
    from keyforge.game import Game

    rng = random.Random(f"{BASE_SEED}:{a}:{b}:{unit}")
    (d1, _), (d2, _) = deal(rng)
    d1, d2 = Deck(name="A", pods=d1.pods), Deck(name="B", pods=d2.pods)
    points, stats = [], {a: [0.0, 0], b: [0.0, 0]}
    first = rng.choice((1, 2))  # the seat that starts; swapped with the decks, so each deck and bot starts once
    for flip in (False, True):
        seats = {1: b if flip else a, 2: a if flip else b}
        g = Game(GameConfig(decks=(d1, d2), seed=rng.randrange(1, 2**31), max_turns=MAX_TURNS, first_player=first))
        bots = {pid: Bot(BY_KEY[k], rng.randrange(2**31), CountingClient(port, authkey) if BY_KEY[k].uses_network else None)
                for pid, k in seats.items()}
        while not g.is_over:
            pid = g.pending_decision.player
            t = time.perf_counter()
            choice = bots[pid].choose(g, pid)
            stats[seats[pid]][0] += time.perf_counter() - t
            stats[seats[pid]][1] += 1
            g.submit(choice)
        winner = g.result.get("winner")
        points.append(0.5 if winner is None else float(seats[winner] == a))
    return a, b, unit, sum(points), stats


def pairings():
    keys = [b.key for b in ROSTER]
    return [(keys[i], keys[i + d]) for d in (1, 2) for i in range(len(keys) - d)]


def fit_and_write(rows, out):
    from webplay.fit import fit_ratings

    table = fit_ratings([b.key for b in ROSTER], rows, anchor="heuristic")
    timing = {}
    for r in rows:
        for k, (s, n) in r["stats"].items():
            t = timing.setdefault(k, [0.0, 0])
            t[0] += s
            t[1] += n
    data = {
        "note": "Elo on real decks of similar SAS (webplay/dealing.py), HeuristicBot = 0 (webtools/calibrate.py).", "network": RUN, "max_turns": MAX_TURNS,
        "bots": [{"key": b.key, "elo": round(table[b.key][0], 1), "se": round(table[b.key][1], 1),
                  "seconds_per_decision": round(timing[b.key][0] / max(1, timing[b.key][1]), 4)} for b in ROSTER],
        "pairings": [{"a": a, "b": b, "games": g, "a_score": round(p / g, 4)} for (a, b), (p, g) in sorted(_totals(rows).items())],
    }
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
        f.write("\n")
    return data


def _totals(rows):
    out = {}
    for r in rows:
        p, g = out.get((r["a"], r["b"]), (0.0, 0))
        out[(r["a"], r["b"])] = (p + r["points"], g + 2)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=6150)
    ap.add_argument("--authkey", default="keyforge")
    ap.add_argument("--games", type=int, default=200, help="per pairing")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--only-fit", action="store_true")
    ap.add_argument("--bots", nargs="*", help="only pairings between these bots (the weak ones are nearly free)")
    args = ap.parse_args()
    os.makedirs(paths.DATA_DIR, exist_ok=True)
    log = os.path.join(paths.DATA_DIR, "calibration.jsonl")
    rows = [json.loads(l) for l in open(log, encoding="utf-8")] if os.path.exists(log) else []
    done = {(r["a"], r["b"], r["unit"]) for r in rows}
    # Cheapest first; interleave units so every pairing grows together.
    tasks = [(a, b, u, args.port, args.authkey.encode()) for u in range(args.games // 2) for a, b in pairings()
             if (a, b, u) not in done and (not args.bots or (a in args.bots and b in args.bots))]
    t0 = time.time()
    if tasks and not args.only_fit:
        with mp.Pool(args.workers) as pool, open(log, "a", encoding="utf-8") as f:
            for i, (a, b, unit, pts, stats) in enumerate(pool.imap_unordered(play_unit, tasks), 1):
                row = {"a": a, "b": b, "unit": unit, "points": pts, "stats": stats}
                rows.append(row)
                f.write(json.dumps(row) + "\n")
                f.flush()
                if i % 50 == 0:
                    left = (time.time() - t0) / i * (len(tasks) - i)
                    print(f"{i}/{len(tasks)} units, about {left / 60:.0f} min left", flush=True)
    unplayed = {b.key for b in ROSTER} - {k for r in rows for k in (r["a"], r["b"])}
    if unplayed:  # e.g. after a --bots run on a fresh log: nothing to fit them on yet
        print(f"Not fitted: no games yet for {', '.join(sorted(unplayed))}. bot_ratings.json is unchanged.")
        return
    data = fit_and_write(rows, paths.RATINGS_PATH)
    for b in data["bots"]:
        print(f"{b['key']:10s} {b['elo']:8.1f} +/- {b['se']:.1f}   {b['seconds_per_decision']:.3f} s/decision")
    for p in data["pairings"]:
        print(f"  {p['a']:>10s} vs {p['b']:<10s} {p['a_score']:.3f}  ({p['games']})")


if __name__ == "__main__":
    main()
