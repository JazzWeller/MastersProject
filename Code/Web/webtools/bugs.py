"""Bug reports players sent with the "Report bug" button during a game.

    python -m webtools.bugs                  every report, newest last
    python -m webtools.bugs 3                report 3 in full: what they wrote, the game log, the choice they were on
    python -m webtools.bugs 3 --json out.json   the whole saved state (board, decision, log, decks, deal) as a file
    python -m webtools.bugs 3 --desktop      add the game to the desktop app's Past Games, to step through it there

Reads the database only (safe while the site runs), except --desktop, which writes the desktop app's history
(Code/GUI/data/history.sqlite3, or $KEYFORGE_HISTORY_DB). The tutorial's game can't be replayed there (its bot and
setup are the tutorial's own), but its state is saved like any other.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sqlite3
import sys
import zlib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from webplay import paths  # noqa: E402,F401 -- the import path


def when(t) -> str:
    return datetime.datetime.fromtimestamp(t).strftime("%b %d %I:%M %p") if t else "-"


def headline(b) -> str:
    return f"#{b['id']}  {when(b['created'])}  {b['name']}  {b['mode']} game vs {b['bot']}, turn {b['turn']}"


def show(b, log_lines: int) -> None:
    state = json.loads(b["state"])
    print(headline(b))
    print(f"\nWhat they wrote ({when(b['written'])}):" if b["text"] else "\nThey didn't write anything.")
    if b["text"]:
        print("    " + b["text"].replace("\n", "\n    "))
    log = state.get("log") or []
    print(f"\nLast {min(log_lines, len(log))} of {len(log)} log lines (as the player saw them):")
    for line in log[-log_lines:]:
        print("    " + line["t"])
    d = state.get("decision")
    if state.get("bot_thinking"):
        print("\nThe bot was thinking when they pressed the button.")
    elif d:
        print(f"\nThey were choosing: {d.get('prompt', d.get('kind'))}")
        for i, o in enumerate(d.get("options", [])):
            print(f"    {i}: {o.get('label') or o.get('short') or o}")
    print(f"\nReplayable record: {'yes' if b['record'] else 'no'}, {len(json.loads(zlib.decompress(b['record']))['choices']) if b['record'] else 0} choices"
          + (f"; deal seed {state['deal']['seed']}{' (rematch, decks swapped)' if state['deal'].get('swapped') else ''}" if state.get("deal") else ""))


def to_desktop(b) -> int:
    """Replays the record and stores it in the desktop app's history; returns its Past Games id."""
    from gui.history import GameHistory, decode_record
    from keyforge.replay import replay

    if b["mode"] == "guided":
        raise SystemExit("The tutorial's game can't be replayed in the desktop app; use --json to see its state.")
    config, choices = decode_record(b["record"])
    game = replay(config, choices)
    history = GameHistory()
    gid = history.start(config, "human", "bot", game)
    history.update(gid, config, game, abandoned=not game.is_over)
    history.close()
    return gid


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("id", type=int, nargs="?", help="show this report in full")
    ap.add_argument("--json", metavar="FILE", help="write the report's whole saved state to FILE")
    ap.add_argument("--desktop", action="store_true", help="add the game to the desktop app's Past Games")
    ap.add_argument("--log", type=int, default=30, help="log lines to show (default 30)")
    ap.add_argument("--db", default=os.path.join(paths.DATA_DIR, "webplay.sqlite3"))
    args = ap.parse_args()
    db = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='bug_reports'").fetchall():
        print("No bug reports yet.")
        return
    rows = db.execute("SELECT b.*, p.name FROM bug_reports b JOIN players p ON p.id = b.player_id ORDER BY b.id").fetchall()
    if args.id is None:
        for b in rows:
            text = (b["text"] or "(nothing written)").replace("\n", " ")
            print(headline(b) + "\n    " + (text if len(text) <= 100 else text[:97] + "..."))
        print(f"\n{len(rows)} report(s). `python -m webtools.bugs ID` shows one in full.")
        return
    b = next((r for r in rows if r["id"] == args.id), None)
    if b is None:
        raise SystemExit(f"No report #{args.id}.")
    show(b, args.log)
    if args.json:
        out = {k: b[k] for k in b.keys() if k not in ("record", "state")}
        out["state"] = json.loads(b["state"])
        out["record"] = json.loads(zlib.decompress(b["record"])) if b["record"] else None
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)
        print(f"\nWrote {args.json}")
    if args.desktop:
        print(f"\nAdded to the desktop app's Past Games as game {to_desktop(b)}.")


if __name__ == "__main__":
    main()
