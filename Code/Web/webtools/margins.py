"""Measure how games end, not only who wins: keys and Æmber at the end of deck-swapped bot games.

    python -m webtools.margins --port 6150 [--games 300] [--workers 6]

The rating uses these to learn how much a 3-0 win says beyond a 3-2 win, and how much one deck pair decides
(each unit is one fresh deal of two decks, webplay/dealing.py, played twice with the decks swapped, as in calibrate.py).
Finished units go to data/margins.jsonl, so stopping and rerunning resumes.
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
from webplay.roster import BY_KEY, Bot, CountingClient  # noqa: E402

MAX_TURNS = 200
BASE_SEED = 9_000_000  # no overlap with calibrate.py's 7,000,000 or the ladders' 3,000,000
BOTS = ["random", "mix75", "mix50", "mix25", "heuristic", "policy"]  # the range players land in; the search bots are slow


def play_unit(task):
    """Both games of one deck pair: per game, who started, the result and both sides' keys and Æmber."""
    a, b, unit, port, authkey = task
    import random

    from keyforge.cards.decks import Deck

    from webplay.dealing import deal
    from keyforge.config import GameConfig
    from keyforge.game import Game

    rng = random.Random(f"{BASE_SEED}:{a}:{b}:{unit}")
    (d1, _), (d2, _) = deal(rng)
    d1, d2 = Deck(name="A", pods=d1.pods), Deck(name="B", pods=d2.pods)
    first = rng.choice((1, 2))
    games = []
    for flip in (False, True):
        seats = {1: b if flip else a, 2: a if flip else b}
        g = Game(GameConfig(decks=(d1, d2), seed=rng.randrange(1, 2**31), max_turns=MAX_TURNS, first_player=first))
        bots = {pid: Bot(BY_KEY[k], rng.randrange(2**31), CountingClient(port, authkey) if BY_KEY[k].uses_network else None)
                for pid, k in seats.items()}
        while not g.is_over:
            pid = g.pending_decision.player
            g.submit(bots[pid].choose(g, pid))
        winner = g.result.get("winner")
        sa, sb = (2, 1) if flip else (1, 2)  # a's seat, b's seat
        games.append({"a_deck": "B" if flip else "A", "a_first": first == sa, "score": 0.5 if winner is None else float(winner == sa),
                      "reason": g.result.get("reason", ""), "turns": g.turn_number,
                      "keys": [g.players[sa].keys, g.players[sb].keys], "aember": [g.players[sa].aember, g.players[sb].aember]})
    return a, b, unit, games


def pairings():
    return [(BOTS[i], BOTS[i + d]) for d in (1, 2) for i in range(len(BOTS) - d)]


def start_network(port: int, authkey: bytes):
    """The policy bot's network in WSL, started as the website starts it; it exits when its stdin closes."""
    import subprocess

    from webplay.roster import RUN

    ckpt_dir = os.path.join(paths.NON_GUI_DIR, "results", "m11", RUN)
    with open(os.path.join(ckpt_dir, "best.json"), encoding="utf-8") as f:
        name = json.load(f)["checkpoint"]
    ckpt = next(os.path.join(ckpt_dir, "checkpoints", n) for n in os.listdir(os.path.join(ckpt_dir, "checkpoints")) if n.startswith(name))

    def wsl(path):
        drive, rest = os.path.splitdrive(os.path.abspath(path))
        return "/mnt/" + drive[0].lower() + rest.replace("\\", "/")

    cmd = (f"cd '{wsl(paths.NON_GUI_DIR)}' && PYTHONDONTWRITEBYTECODE=1 exec ~/torchenv/bin/python "
           f"'{wsl(os.path.join(paths.WEB_DIR, 'webplay', 'net_server.py'))}' '{wsl(ckpt)}' --port {port}")
    proc = subprocess.Popen(["wsl.exe", "-d", "Ubuntu", "--", "bash", "-c", cmd], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
    proc.stdin.write(authkey + b"\n")
    proc.stdin.flush()
    for raw in proc.stdout:
        if raw.decode(errors="replace").startswith("ready"):
            break
    else:
        raise RuntimeError("the network didn't start")
    return proc


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=6150)
    ap.add_argument("--authkey", default="keyforge")
    ap.add_argument("--games", type=int, default=300, help="per pairing")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--start-net", action="store_true", help="start the policy bot's network here (WSL) for the run")
    args = ap.parse_args()
    os.makedirs(paths.DATA_DIR, exist_ok=True)
    log = os.path.join(paths.DATA_DIR, "margins.jsonl")
    done = {(r["a"], r["b"], r["unit"]) for r in map(json.loads, open(log, encoding="utf-8"))} if os.path.exists(log) else set()
    tasks = [(a, b, u, args.port, args.authkey.encode()) for u in range(args.games // 2) for a, b in pairings() if (a, b, u) not in done]
    net = start_network(args.port, args.authkey.encode()) if args.start_net and tasks else None
    t0 = time.time()
    try:
        _run(args, tasks, log, t0)
    finally:
        if net:
            net.stdin.close()


def _run(args, tasks, log, t0):
    with mp.Pool(args.workers) as pool, open(log, "a", encoding="utf-8") as f:
        for i, (a, b, unit, games) in enumerate(pool.imap_unordered(play_unit, tasks), 1):
            f.write(json.dumps({"a": a, "b": b, "unit": unit, "games": games}) + "\n")
            f.flush()
            if i % 50 == 0 or i == len(tasks):
                left = (time.time() - t0) / i * (len(tasks) - i)
                print(f"{i}/{len(tasks)} units, about {left / 60:.0f} min left", flush=True)


if __name__ == "__main__":
    main()
