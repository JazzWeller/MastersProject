#!/usr/bin/env python3
"""Finds the self-play games with the longest turns played by a run's best network, and copies just those games
(choice record + config, a few KB each) into the repository, so a turn can be replayed and filmed off the cluster.

    python -m tools.find_long_turns [real-v1 m11-v1] [--top 10] [--per-shard 400] [--workers 4] [--out results/demo]

A run's games are in `$KEYFORGE_DATA/runs/<run>/shards/actor_*.bin` (agent/selfplay.py: one pickled frame per finished
game, appended in the order games end). Only games whose `meta.checkpoint` is the run's final `best.json` network
count, since those are the games that network played on both sides. Each shard is read from its end backwards, so the
scan stops at the first older game and never reads the rest of the shard. The first `games_per_worker` such games in
each shard are dropped too: they started under the previous network and got the new tag when they ended.

A turn's length is the number of recorded decisions its active player made. These are positions where the search
ran, so forced decisions (one legal option) don't count. The engine isn't needed, so a record made by an older
engine is still scored. Replaying one needs that engine: each saved game keeps its `rules_hash`.

Writes `<out>/index.json` (every run's scan counts and the top games, longest first) and
`<out>/<run>/<worker>-<index>.json` per top game: meta, outcome, the longest turn, every turn's length per seat,
`choice_record` and `config`. Note that self-play moves include training noise (Dirichlet root noise, temperature
on each seat's first moves, playout-cap sims), so they are not identical to the network's evaluation play.
"""

from __future__ import annotations

import argparse
import glob
import json
import multiprocessing as mp
import os
import pickle
import struct
import sys
import time
from collections import Counter

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

FRAME = struct.Struct("<I")  # agent/selfplay.py FRAME
DEFAULT_RUNS = ("real-v1", "m11-v1")  # real-v1: top of the real-deck ladder; m11-v1: the website's network


def frame_offsets(path: str) -> list:
    """(offset of body, length) of every complete frame: walks the 4-byte headers only."""
    out, size = [], os.path.getsize(path)
    with open(path, "rb") as f:
        at = 0
        while at + 4 <= size:
            f.seek(at)
            (n,) = FRAME.unpack(f.read(4))
            if at + 4 + n > size:
                break  # a half-written last frame
            out.append((at + 4, n))
            at += 4 + n
    return out


def turn_lengths(positions) -> dict:
    """{turn: {seat: decisions}} from a record's searched positions (value-only copies skipped)."""
    by = {}
    for p in positions:
        if p.get("value_only"):
            continue
        t = by.setdefault(int(p["turn"]), Counter())
        t[int(p["seat"])] += 1
    return {t: dict(c) for t, c in by.items()}


def longest(turns: dict):
    """(decisions, turn, seat) of the longest turn: a turn's active player is the seat with most decisions in it."""
    best = (0, 0, 0)
    for t, c in turns.items():
        seat, n = max(c.items(), key=lambda kv: (kv[1], -kv[0]))
        best = max(best, (n, t, seat))
    return best


def scan_shard(task):
    """The top games of one shard: [(decisions, turn, seat, path, offset, length)], plus counts."""
    path, tag, per_shard, skip, top = task
    hits, scanned = [], 0
    offsets = frame_offsets(path)
    tagged = []  # newest first
    with open(path, "rb") as f:
        for off, n in reversed(offsets):
            f.seek(off)
            rec = pickle.loads(f.read(n))
            scanned += 1
            if (rec.get("meta") or {}).get("checkpoint") == tag:
                tagged.append((off, n, rec))
                if len(tagged) >= per_shard + skip:
                    break
            elif tagged:
                break  # games are in end order: everything before here is an earlier network's
    if len(tagged) >= per_shard + skip:
        tagged = tagged[:per_shard]  # stopped before the oldest ones: no straddlers among these
    else:
        tagged = tagged[:max(0, len(tagged) - skip)]  # the oldest `skip` may have started under the previous network
    for off, n, rec in tagged:
        d, t, s = longest(turn_lengths(rec.get("positions") or []))
        hits.append((d, t, s, path, off, n))
    hits.sort(reverse=True)
    return {"hits": hits[:top], "frames": len(offsets), "scanned": scanned, "games": len(tagged)}


def load_record(path, off, n):
    with open(path, "rb") as f:
        f.seek(off)
        return pickle.loads(f.read(n))


def scan_run(run: str, args, pool) -> dict:
    from agent.telemetry import runs_root

    root = os.path.join(runs_root(), run)
    with open(os.path.join(root, "best.json"), encoding="utf-8") as f:
        best = json.load(f)
    with open(os.path.join(root, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    skip = int((cfg.get("selfplay") or {}).get("games_per_worker") or 16) if best.get("promotions") else 0  # an actor's concurrent games
    shards = sorted(glob.glob(os.path.join(root, "shards", "actor_*.bin")))
    t0 = time.time()
    tasks = [(p, best["checkpoint"], args.per_shard, skip, args.top) for p in shards]
    hits, frames, scanned, games = [], 0, 0, 0
    for r in pool.imap_unordered(scan_shard, tasks):
        hits += r["hits"]
        frames, scanned, games = frames + r["frames"], scanned + r["scanned"], games + r["games"]
    hits.sort(reverse=True)
    out_dir = os.path.join(args.out, run)
    os.makedirs(out_dir, exist_ok=True)
    top = []
    for d, t, s, path, off, n in hits[:args.top]:
        rec = load_record(path, off, n)
        meta = rec.get("meta") or {}
        name = f"{meta.get('worker')}-{meta.get('index')}.json"
        turns = turn_lengths(rec.get("positions") or [])
        game = {"run": run, "checkpoint": best["checkpoint"], "meta": meta, "outcome": rec.get("outcome"),
                "longest": {"decisions": d, "turn": t, "seat": s},
                "turns": {str(k): v for k, v in sorted(turns.items())},
                "choice_record": rec.get("choice_record"), "config": rec.get("config")}
        with open(os.path.join(out_dir, name), "w", encoding="utf-8") as f:
            json.dump(game, f, separators=(",", ":"), default=str)
        top.append({"file": f"{run}/{name}", "decisions": d, "turn": t, "seat": s, "turns": meta.get("turns"),
                    "reason": meta.get("reason"), "decks": meta.get("decks"),
                    "replayable": bool(rec.get("config")), "rules_hash": (rec.get("config") or {}).get("rules_hash")})
    summary = {"run": run, "best": best, "shards": len(shards), "frames": frames, "scanned": scanned,
               "games_by_best": games, "dropped_per_shard": skip, "seconds": round(time.time() - t0, 1), "top": top}
    print(f"{run}: {len(shards)} shards, {frames} games on disk, read {scanned}, {games} by the best network "
          f"({summary['seconds']} s); longest turn {top[0]['decisions'] if top else '-'} decisions", flush=True)
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="*", default=list(DEFAULT_RUNS))
    ap.add_argument("--top", type=int, default=10, help="games kept per run")
    ap.add_argument("--per-shard", type=int, default=400, help="most recent best-network games read per shard")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "demo"))
    ap.add_argument("--push", action="store_true", help="commit just <out> and push it (git pull --rebase first)")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    with mp.Pool(args.workers) as pool:
        runs = [scan_run(r, args, pool) for r in args.runs]
    with open(os.path.join(args.out, "index.json"), "w", encoding="utf-8") as f:
        json.dump({"runs": runs}, f, indent=1, default=str)
    for r in runs:
        for g in r["top"][:3]:
            print(f"  {g['file']}: turn {g['turn']} (seat {g['seat']}), {g['decisions']} decisions", flush=True)
    if args.push:
        push(args.out, args.runs)
    return 0


def push(out: str, runs) -> None:
    import subprocess

    def git(*a, check=True):
        return subprocess.run(["git", *a], cwd=out, check=check)

    git("add", "--", ".")
    if git("diff", "--cached", "--quiet", "--", ".", check=False).returncode == 0:
        print("results unchanged: nothing to push", flush=True)
        return
    git("commit", "-m", f"Longest turns by the best networks of {', '.join(runs)} (tools.find_long_turns)", "--", ".")
    git("pull", "--rebase", "--autostash")
    git("push")
    print("pushed", flush=True)


if __name__ == "__main__":
    sys.exit(main())
