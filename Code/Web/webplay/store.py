"""Players and games, in SQLite (data/webplay.sqlite3).

A name is all it takes to sign in, from any device. Each signed-in browser keeps a token, stored here as a hash (the
players table's token_hash and code_hash are left over from when names had return codes). Ratings are never stored:
they're recomputed from the games.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import sqlite3
import threading
import time
import zlib
from typing import List, Optional

from . import paths

_SCHEMA = """
CREATE TABLE IF NOT EXISTS players (
    id INTEGER PRIMARY KEY, name TEXT NOT NULL, name_key TEXT NOT NULL UNIQUE, token_hash TEXT NOT NULL,
    code_hash TEXT NOT NULL, level TEXT NOT NULL, tutorial_done INTEGER NOT NULL DEFAULT 0, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS games (
    id INTEGER PRIMARY KEY, player_id INTEGER NOT NULL REFERENCES players(id), bot TEXT NOT NULL, bot_elo REAL NOT NULL,
    score REAL, rated INTEGER NOT NULL, reason TEXT NOT NULL, turns INTEGER NOT NULL, started REAL NOT NULL,
    ended REAL NOT NULL, record BLOB);
CREATE TABLE IF NOT EXISTS tutorials (
    id INTEGER PRIMARY KEY, player_id INTEGER NOT NULL REFERENCES players(id), started REAL NOT NULL, ended REAL,
    step INTEGER NOT NULL DEFAULT 0, steps INTEGER, turns INTEGER NOT NULL DEFAULT 0, reason TEXT, finished INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS bug_reports (
    id INTEGER PRIMARY KEY, player_id INTEGER NOT NULL REFERENCES players(id), created REAL NOT NULL, mode TEXT NOT NULL,
    bot TEXT NOT NULL, turn INTEGER NOT NULL, game_id INTEGER, tutorial_id INTEGER, record BLOB, state TEXT NOT NULL,
    text TEXT, written REAL);
CREATE TABLE IF NOT EXISTS sessions (token_hash TEXT PRIMARY KEY, player_id INTEGER NOT NULL REFERENCES players(id));
INSERT OR IGNORE INTO sessions SELECT token_hash, id FROM players WHERE token_hash != '';
CREATE INDEX IF NOT EXISTS games_player ON games(player_id, ended);
"""
NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _\-]{1,18}[A-Za-z0-9]")


class AccountError(Exception):
    """A name or sign-in problem, worded for the player."""


def _hash(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def clean_name(raw: str) -> str:
    name = " ".join(raw.split()) if isinstance(raw, str) else ""
    if not NAME_RE.fullmatch(name):
        raise AccountError("Use 3 to 20 letters, numbers, spaces, dashes or underscores.")
    return name


class Store:
    def __init__(self, path: Optional[str] = None):
        if path is None:
            os.makedirs(paths.DATA_DIR, exist_ok=True)
            path = os.path.join(paths.DATA_DIR, "webplay.sqlite3")
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(_SCHEMA)
        have = {r["name"] for r in self._db.execute("PRAGMA table_info(games)")}
        for col, kind in (("deal", "TEXT"), ("swapped", "INTEGER NOT NULL DEFAULT 0"), ("keys", "TEXT")):
            if col not in have:  # added 2026-12-04: rematches with the decks swapped; keys only recorded, never rated
                self._db.execute(f"ALTER TABLE games ADD COLUMN {col} {kind}")
        self._db.commit()
        self._lock = threading.Lock()

    def _all(self, sql, *args) -> List[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, args).fetchall()

    def _write(self, sql, *args) -> int:
        with self._lock, self._db:
            return self._db.execute(sql, args).lastrowid

    # ------------------------------------------------------------ players ----
    def register(self, raw_name: str, level: str):
        """A new player: (player row, token)."""
        name = clean_name(raw_name)
        try:
            pid = self._write("INSERT INTO players (name, name_key, token_hash, code_hash, level, created) VALUES (?,?,'','',?,?)",
                              name, name.casefold(), level, time.time())
        except sqlite3.IntegrityError:
            raise AccountError("That name is taken. If it's yours, sign in below.") from None
        return self.player(pid), self._new_token(pid)

    def sign_in(self, raw_name: str):
        """Back in by name alone: (player row, token). Other devices stay signed in."""
        rows = self._all("SELECT * FROM players WHERE name_key=?", clean_name(raw_name).casefold())
        if not rows:
            raise AccountError("No player has that name yet.")
        return rows[0], self._new_token(rows[0]["id"])

    def _new_token(self, pid: int) -> str:
        token = secrets.token_urlsafe(24)
        self._write("INSERT INTO sessions (token_hash, player_id) VALUES (?,?)", _hash(token), pid)
        return token

    def sign_out(self, token: Optional[str]) -> None:
        if token:
            self._write("DELETE FROM sessions WHERE token_hash=?", _hash(token))

    def by_token(self, token: Optional[str]):
        rows = self._all("SELECT p.* FROM players p JOIN sessions s ON s.player_id = p.id WHERE s.token_hash=?",
                         _hash(token)) if token else []
        return rows[0] if rows else None

    def player(self, pid: int):
        return self._all("SELECT * FROM players WHERE id=?", pid)[0]

    def finish_tutorial(self, pid: int) -> None:
        self._write("UPDATE players SET tutorial_done=1 WHERE id=?", pid)

    def start_tutorial(self, pid: int) -> int:
        """A tutorial game began (added 2026-12-05; earlier ones left no trace but tutorial_done). Written at once, so a
        start shows even if the server stops before it ends: `ended` is then empty."""
        return self._write("INSERT INTO tutorials (player_id, started) VALUES (?,?)", pid, time.time())

    def end_tutorial(self, tid: int, step: int, steps: Optional[int], turns: int, reason: str, finished: bool) -> None:
        """`step`: the furthest of the guide's `steps` the player was shown (1-based; 0 = none yet)."""
        self._write("UPDATE tutorials SET ended=?, step=?, steps=?, turns=?, reason=?, finished=? WHERE id=?",
                    time.time(), step, steps, turns, reason, int(finished), tid)

    def tutorials(self, player_id):
        return self._all("SELECT * FROM tutorials WHERE player_id=? ORDER BY id", player_id)

    # -------------------------------------------------------------- games ----
    def add_game(self, player_id, bot, bot_elo, score, rated, reason, turns, started, record=None,
                 deal=None, swapped=False, keys=None) -> int:
        """`deal`: the seed both games of a pair deal their decks from (the rematch has `swapped`); `keys`: [player's, bot's]."""
        return self._write(
            "INSERT INTO games (player_id, bot, bot_elo, score, rated, reason, turns, started, ended, record, deal, swapped, keys) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            player_id, bot, bot_elo, score, int(rated), reason, turns, started, time.time(), record,
            deal, int(swapped), None if keys is None else ",".join(map(str, keys)))

    def rated_results(self, player_id):
        """Oldest first, for Rating.replay: a game and its rematch share `pair`."""
        return [{"bot": r["bot"], "bot_elo": r["bot_elo"], "score": r["score"], "pair": r["deal"], "swapped": bool(r["swapped"])}
                for r in self._all("SELECT bot, bot_elo, score, deal, swapped FROM games WHERE player_id=? AND rated=1 ORDER BY id",
                                   player_id)]

    def recent_games(self, player_id, n=10):
        return self._all("SELECT bot, score, rated, reason, turns, ended FROM games WHERE player_id=? ORDER BY id DESC LIMIT ?",
                         player_id, n)

    def rated_players(self):
        return self._all("SELECT * FROM players WHERE id IN (SELECT player_id FROM games WHERE rated=1)")

    # -------------------------------------------------------- bug reports ----
    def add_bug(self, player_id, mode, bot, turn, config, choices, state, game_id=None, tutorial_id=None) -> int:
        """A game stopped with "Report a bug" (added 2026-12-06), stored before the player writes anything. `record` is
        gui.history's format (zlib'd JSON of config and choices), so `decode_record` and `keyforge.replay` read it;
        `state`: what the player's page showed (board, decision, log, decks), as JSON."""
        record = None if config is None else zlib.compress(
            json.dumps({"format": 1, "config": config, "choices": choices}, separators=(",", ":")).encode(), 9)
        return self._write("INSERT INTO bug_reports (player_id, created, mode, bot, turn, game_id, tutorial_id, record, state) "
                           "VALUES (?,?,?,?,?,?,?,?,?)", player_id, time.time(), mode, bot, turn, game_id, tutorial_id, record,
                           json.dumps(state, separators=(",", ":")))

    def write_bug(self, bug_id: int, player_id: int, text: str) -> bool:
        """The player's description; only theirs, and only once."""
        with self._lock, self._db:
            return self._db.execute("UPDATE bug_reports SET text=?, written=? WHERE id=? AND player_id=? AND text IS NULL",
                                    (text, time.time(), bug_id, player_id)).rowcount == 1

    def bugs(self):
        return self._all("SELECT b.*, p.name FROM bug_reports b JOIN players p ON p.id = b.player_id ORDER BY b.id")
