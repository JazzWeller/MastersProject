"""Players and games, in SQLite (data/webplay.sqlite3).

A name belongs to whoever first used it. Their browser keeps a secret token; on another device the return code lets
them back in. Only hashes of the two are stored. Ratings are never stored: they're recomputed from the games.
"""

from __future__ import annotations

import hashlib
import os
import re
import secrets
import sqlite3
import threading
import time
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
CREATE INDEX IF NOT EXISTS games_player ON games(player_id, ended);
"""
NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _\-]{1,18}[A-Za-z0-9]")
_CODE_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"  # no look-alikes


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
        self._lock = threading.Lock()

    def _all(self, sql, *args) -> List[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, args).fetchall()

    def _write(self, sql, *args) -> int:
        with self._lock, self._db:
            return self._db.execute(sql, args).lastrowid

    # ------------------------------------------------------------ players ----
    def register(self, raw_name: str, level: str):
        """A new player: (player row, token, return code)."""
        name = clean_name(raw_name)
        token = secrets.token_urlsafe(24)
        code = "".join(secrets.choice(_CODE_ALPHABET) for _ in range(8))
        try:
            pid = self._write(
                "INSERT INTO players (name, name_key, token_hash, code_hash, level, created) VALUES (?,?,?,?,?,?)",
                name, name.casefold(), _hash(token), _hash(code), level, time.time())
        except sqlite3.IntegrityError:
            raise AccountError("That name is taken. If it's yours, enter your return code.") from None
        return self.player(pid), token, code

    def sign_in(self, raw_name: str, code: str):
        """Back in with a return code: (player row, new token). The old browser's token stops working."""
        rows = self._all("SELECT * FROM players WHERE name_key=?", clean_name(raw_name).casefold())
        if not rows or not secrets.compare_digest(rows[0]["code_hash"], _hash(str(code).strip().upper())):
            raise AccountError("That name and return code don't match.")
        token = secrets.token_urlsafe(24)
        self._write("UPDATE players SET token_hash=? WHERE id=?", _hash(token), rows[0]["id"])
        return rows[0], token

    def by_token(self, token: Optional[str]):
        rows = self._all("SELECT * FROM players WHERE token_hash=?", _hash(token)) if token else []
        return rows[0] if rows else None

    def player(self, pid: int):
        return self._all("SELECT * FROM players WHERE id=?", pid)[0]

    def finish_tutorial(self, pid: int) -> None:
        self._write("UPDATE players SET tutorial_done=1 WHERE id=?", pid)

    # -------------------------------------------------------------- games ----
    def add_game(self, player_id, bot, bot_elo, score, rated, reason, turns, started, record=None) -> int:
        return self._write(
            "INSERT INTO games (player_id, bot, bot_elo, score, rated, reason, turns, started, ended, record) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            player_id, bot, bot_elo, score, int(rated), reason, turns, started, time.time(), record)

    def rated_results(self, player_id):
        return [(r["bot_elo"], r["score"]) for r in
                self._all("SELECT bot_elo, score FROM games WHERE player_id=? AND rated=1 ORDER BY id", player_id)]

    def recent_games(self, player_id, n=10):
        return self._all("SELECT bot, score, rated, reason, turns, ended FROM games WHERE player_id=? ORDER BY id DESC LIMIT ?",
                         player_id, n)

    def rated_players(self):
        return self._all("SELECT * FROM players WHERE id IN (SELECT player_id FROM games WHERE rated=1)")
