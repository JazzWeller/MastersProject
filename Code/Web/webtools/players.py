"""Who has signed up, how far each got in the tutorial, and how many games each has played.

    python -m webtools.players [--db data/webplay.sqlite3]

Reads the database only (safe while the site runs). Tutorial attempts are recorded from 2026-12-05 on; a player who
finished one before that shows "done" with no attempts listed.
"""

from __future__ import annotations

import argparse
import datetime
import os
import sqlite3

TRACKED_FROM = datetime.datetime(2026, 12, 5, 20, 12).timestamp()  # tutorial starts are recorded from this restart on


def when(t) -> str:
    return datetime.datetime.fromtimestamp(t).strftime("%b %d %I:%M %p") if t else "-"


def tutorial_summary(rows, done: bool, joined: float) -> str:
    if not rows:
        if done:
            return "finished (before attempts were recorded)"
        return "never started" if joined >= TRACKED_FROM else "not finished; whether they started wasn't recorded then"
    parts = []
    for r in rows:
        if r["finished"]:
            parts.append(f"finished {when(r['ended'])}")
        elif r["ended"] is None:
            parts.append(f"started {when(r['started'])}, no end recorded (server stopped?)")
        else:
            parts.append(f"left at step {r['step']}/{r['steps'] or '?'} on turn {r['turns']} ({r['reason']}) {when(r['ended'])}")
    return f"{len(rows)} attempt(s): " + "; ".join(parts)


def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", default=os.path.join(here, "data", "webplay.sqlite3"))
    args = ap.parse_args()
    db = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    has_tutorials = bool(db.execute("SELECT 1 FROM sqlite_master WHERE name='tutorials'").fetchall())
    players = db.execute("SELECT * FROM players ORDER BY created").fetchall()
    played = 0
    for p in players:
        games = db.execute("SELECT count(*) n, coalesce(sum(rated), 0) rated FROM games WHERE player_id=?", (p["id"],)).fetchone()
        played += games["n"] > 0
        tries = db.execute("SELECT * FROM tutorials WHERE player_id=? ORDER BY id", (p["id"],)).fetchall() if has_tutorials else []
        print(f"{p['name']}  ({p['level']}, joined {when(p['created'])})")
        print(f"    tutorial: {tutorial_summary(tries, bool(p['tutorial_done']), p['created'])}")
        print(f"    games: {games['n']} ({games['rated']} rated)")
    print(f"\n{len(players)} names entered, {played} played at least one game.")


if __name__ == "__main__":
    main()
