"""The KeyForge website: `python server.py` (or start.ps1). See README.md."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import multiprocessing as mp
import os
import re
import secrets
import subprocess
import time
from collections import OrderedDict, deque
from typing import Dict, Optional, Tuple

from aiohttp import WSMsgType, web

from webplay import boardview, game_proc, paths
from webplay.load import GpuMeter, LoadMonitor
from webplay.rating import LEVELS, Rating
from webplay.roster import BY_KEY, ROSTER, RUN, WEAKEST, load_ratings
from webplay.store import AccountError, Store

log = logging.getLogger("keyforge")
IDLE_LIMIT = 300.0  # seconds without a move before a game is given up
AWAY_LIMIT = 120.0  # seconds with the page closed before a game is given up
QUEUE_AWAY = 20.0  # seconds a queue place survives a dropped connection
LEAVE_LIMIT = 90.0  # seconds a leaver's game may take to play out the bot's next turn before it is given up unrated
COOKIE = "kf_token"
MAX_SOCKETS_PER_IP = int(os.environ.get("KEYFORGE_WEB_SOCKETS_PER_IP", 8))
MAX_SOCKETS = 400
BUG_TEXT = 4000  # longest bug report kept, in characters
MAX_TRIES = int(os.environ.get("KEYFORGE_WEB_TRIES", 10))  # sign-ups and sign-ins a minute per address


class Net:
    """The bots' network, run in WSL; restarted if it stops."""

    def __init__(self, port: int, monitor: LoadMonitor):
        self.port, self.monitor = port, monitor
        self.authkey = secrets.token_hex(16).encode()
        self.ready = False
        self._proc: Optional[asyncio.subprocess.Process] = None
        self._last = None

    async def run(self):
        here = paths.WEB_DIR
        ckpt_dir = os.path.join(paths.NON_GUI_DIR, "results", "m11", RUN)
        with open(os.path.join(ckpt_dir, "best.json"), encoding="utf-8") as f:
            name = json.load(f)["checkpoint"]
        ckpt = next(os.path.join(ckpt_dir, "checkpoints", n) for n in os.listdir(os.path.join(ckpt_dir, "checkpoints")) if n.startswith(name))

        def wsl(path):
            drive, rest = os.path.splitdrive(os.path.abspath(path))
            return "/mnt/" + drive[0].lower() + rest.replace("\\", "/")

        cmd = (f"cd '{wsl(paths.NON_GUI_DIR)}' && PYTHONDONTWRITEBYTECODE=1 exec ~/torchenv/bin/python "
               f"'{wsl(os.path.join(here, 'webplay', 'net_server.py'))}' '{wsl(ckpt)}' --port {self.port}")
        while True:
            self.ready, self._last = False, None
            self._proc = await asyncio.create_subprocess_exec(
                "wsl.exe", "-d", "Ubuntu", "--", "bash", "-c", cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
            self._proc.stdin.write(self.authkey + b"\n")
            await self._proc.stdin.drain()
            async for raw in self._proc.stdout:
                line = raw.decode(errors="replace").strip()
                if line.startswith("ready"):
                    self.ready = True
                    log.info("network %s", line)
                elif line.startswith("stats"):
                    self._stats(*map(float, line.split()[1:]))
                elif line:
                    log.warning("network: %s", line)
            log.error("the network stopped; restarting it in 5 s")
            await asyncio.sleep(5)

    def _stats(self, cpu, gpu, evals):
        if self._last is not None and evals - self._last[2] > 500:
            n = evals - self._last[2]
            for attr, now, before in (("net_cpu_rate", cpu, self._last[0]), ("net_gpu_rate", gpu, self._last[1])):
                rate, old = (now - before) / n, getattr(self.monitor, attr)
                setattr(self.monitor, attr, rate if not old else old + 0.1 * (rate - old))
        if self._last is None or evals - self._last[2] > 500:
            self._last = (cpu, gpu, evals)

    def stop(self):
        if self._proc is not None and self._proc.returncode is None:
            self._proc.stdin.close()  # net_server.py exits with it


MODES = ("rated", "practice", "guided")  # guided: the tutorial game (webplay/guided.py)
TUTOR = {"key": "tutor", "name": "Training bot", "blurb": "follows the tutorial's script", "elo": None}


class Game:
    def __init__(self, server: "Server", player, bot_key: str, rated: bool, deal: dict):
        self.server, self.player, self.spec, self.rated, self.deal = server, player, BY_KEY[bot_key], rated, deal
        self.guided = bool(deal.get("guided"))
        self.id = secrets.token_hex(6)
        self.started = self.last_move = time.time()
        self.turn, self.over = 0, False
        self.leaving, self.left_at = None, 0.0  # why the player left, and when: the bot's next turn is being played out
        self.log, self.decks, self.state = [], None, None
        self.config, self.choices = None, []  # the replayable record so far, for a bug report
        self.proc, self.conn = server.take_process()
        self.guide_step, self.guide_steps = 0, None  # the tutorial: furthest step shown, of how many
        self.tutorial_id = server.store.start_tutorial(player["id"]) if self.guided else None
        self._task = asyncio.create_task(self._run())

    @property
    def my_move(self) -> bool:
        return not self.leaving and self.state is not None and self.state["decision"] is not None

    async def _run(self):
        loop = asyncio.get_running_loop()
        try:
            while True:
                msg = await loop.run_in_executor(self.server.executor, self.conn.recv)
                if msg[0] == "ready":
                    self.conn.send(("start", {"bot": self.spec.key, "port": self.server.net.port,
                                              "authkey": self.server.net.authkey, "seed": self.deal["seed"],
                                              "swapped": self.deal["swapped"], "guided": self.guided}))
                elif msg[0] == "config":
                    self.config = msg[1]
                elif msg[0] == "decks":
                    self.decks = msg[1]
                elif msg[0] == "update":
                    self.state, self.turn = msg[1], msg[1]["turn"]
                    self.choices += self.state.get("choices", ())
                    guide = (self.state["decision"] or {}).get("guide")
                    if guide:
                        self.guide_step, self.guide_steps = max(self.guide_step, guide["step"]), guide["of"]
                    if self.my_move:
                        self.last_move = time.time()
                    first = len(self.log)
                    self.log += self.state["log"]
                    self.server.push(self.player["id"], self.view(first, self.state["events"]))
                elif msg[0] == "bad":
                    self.server.push(self.player["id"], {"type": "notice", "text": "That choice isn't allowed: " + msg[1] + "."})
                    self.server.push(self.player["id"], self.view(len(self.log)))
                elif msg[0] == "report":
                    self.server.monitor.game_report(self.id, msg[1]["cpu"], msg[1]["evals"], msg[1]["rss"])
                elif msg[0] == "over":
                    r = msg[1]
                    self.turn = r["turns"]
                    self.finish(r["score"], r["reason"], r["record"], r.get("keys"))
                    return
                elif msg[0] == "crash":
                    log.error("game %s (%s) crashed:\n%s", self.id, self.spec.key, msg[1])
                    self.finish(None, self.leaving or "crash")
                    return
        except (EOFError, OSError):
            if not self.over:
                log.error("game %s: its process died", self.id)
                self.finish(None, self.leaving or "crash")

    def view(self, first_line: int = 0, events=()) -> dict:
        """`events`: what just happened, to animate; none for a page that's only catching up."""
        return {"type": "game", "id": self.id, "rated": self.rated, "guided": self.guided, "rematch": self.deal["swapped"], "bot": self.bot_card(),
                "board": self.state["board"] if self.state else None, "decision": self.state["decision"] if self.state else None,
                "thinking": bool(self.state and self.state["bot_thinking"]), "events": list(events), "log": self.log[first_line:], "log_from": first_line,
                "decks": self.decks if first_line == 0 else None}

    def bot_card(self) -> dict:
        return TUTOR if self.guided else self.server.bot_card(self.spec.key)

    def pick(self, did, picks):
        if not self.over and self.my_move and type(did) is int:
            self.last_move = time.time()
            self._send(("pick", did, picks))

    def _send(self, msg):
        try:
            self.conn.send(msg)
        except OSError:
            pass

    def forfeit(self, reason: str):
        """The player left, or went away. That ends their turn; the game plays the bot's next turn, and only if the bot wins
        in it is the game a loss. Otherwise it has no result. (The tutorial just stops.)"""
        if self.over or self.leaving:
            return
        if self.guided:
            return self.finish(None, reason)
        self.leaving, self.left_at = reason, time.time()
        self._send(("leave", reason))

    def report_bug(self):
        """The player pressed "Report a bug": the game stops with no result (never rated) and its state is kept."""
        self.finish(None, "bug")

    def _save_bug(self, game_row: Optional[int]) -> int:
        mode = "guided" if self.guided else "rated" if self.rated else "practice"
        state = {"board": self.state["board"] if self.state else None, "decision": self.state["decision"] if self.state else None,
                 "log": self.log, "decks": self.decks, "deal": self.deal, "bot_thinking": bool(self.state and self.state["bot_thinking"])}
        bug = self.server.store.add_bug(self.player["id"], mode, self.spec.key, self.turn, self.config, self.choices, state,
                                        game_row, self.tutorial_id)
        log.info("bug report %d: %s, %s game %s, turn %d", bug, self.player["name"], mode, self.id, self.turn)
        return bug

    def finish(self, score, reason, record=None, keys=None):
        if self.over:
            return
        self.over = True
        self.server.monitor.game_ended(self.id)
        self.server.games.pop(self.player["id"], None)
        pid, rated = self.player["id"], self.rated and score is not None
        before = self.server.rating(pid)
        paired, game_row = rated and self.deal["pair"], None  # an unrated game opens no pair (and a rematch left early stays owed)
        if self.guided:  # the tutorial isn't a game record; winning it (the script's end) finishes the tutorial
            if score == 1:
                self.server.store.finish_tutorial(pid)
            self.server.store.end_tutorial(self.tutorial_id, self.guide_step, self.guide_steps, self.turn, reason, score == 1)
        else:
            game_row = self.server.store.add_game(pid, self.spec.key, self.server.ratings[self.spec.key], score, rated, reason, self.turn,
                                       self.started, record, self.deal["seed"] if paired else None, paired and self.deal["swapped"], keys)
        bug = self._save_bug(game_row) if reason == "bug" else None
        self.server.forget_rating(pid)
        after = self.server.rating(pid)
        self.server.push(pid, {"type": "over", "score": score, "reason": reason, "rated": rated, "guided": self.guided, "turns": self.turn,
                               "bot": self.bot_card(), "before": before.summary(), "after": after.summary(),
                               "rematch_next": bool(self.server.rematch(pid)), "bug": bug,
                               "board": self.state["board"] if self.state else None})
        self._send(("quit",))
        self.server.retire(self.proc)
        self.server.admit_soon()


class Server:
    def __init__(self, store: Store, target: float, net_port: int, force_bot: Optional[str] = None):
        from concurrent.futures import ThreadPoolExecutor

        self.store, self.force_bot = store, force_bot
        self.gpu = GpuMeter()
        self.monitor = LoadMonitor(target, self.gpu)
        self.net = Net(net_port, self.monitor)
        self.ratings = load_ratings()
        self.games: Dict[int, Game] = {}
        self.queue: "OrderedDict[int, dict]" = OrderedDict()  # player id -> {"mode": one of MODES, "since": t}
        self.sockets: Dict[int, set] = {}
        self.last_socket: Dict[int, float] = {}
        self.ip_sockets: Dict[str, int] = {}
        self.attempts: Dict[str, deque] = {}
        self.executor = ThreadPoolExecutor(max_workers=256)
        self._ctx = mp.get_context("spawn")
        self._spare = None
        self._ratings: Dict[int, Rating] = {}
        self._admit = asyncio.Event()
        self._boards = (0.0, [])

    # ---------------------------------------------------------- processes ----
    def _new_process(self):
        ours, theirs = self._ctx.Pipe()
        proc = self._ctx.Process(target=game_proc.run, args=(theirs,), daemon=True)
        proc.start()
        theirs.close()
        return proc, ours

    def take_process(self):
        got = self._spare if self._spare and self._spare[0].is_alive() else self._new_process()
        self._spare = None
        asyncio.get_running_loop().call_later(1.0, self._refill)
        return got

    def _refill(self):
        if self._spare is None:
            self._spare = self._new_process()

    def retire(self, proc):
        def kill():
            if proc.is_alive():
                proc.terminate()

        asyncio.get_running_loop().call_later(3.0, kill)

    # ------------------------------------------------------------ players ----
    def rating(self, pid: int) -> Rating:
        r = self._ratings.get(pid)
        if r is None:
            r = self._ratings[pid] = Rating.replay(self.store.player(pid)["level"], self.store.rated_results(pid))
        return r

    def forget_rating(self, pid: int):
        self._ratings.pop(pid, None)
        self._boards = (0.0, [])

    def bot_card(self, key: str) -> dict:
        s = BY_KEY[key]
        return {"key": key, "name": s.name, "blurb": s.blurb, "elo": round(self.ratings[key])}

    def profile(self, player) -> dict:
        recent = [{"bot": self.bot_card(g["bot"]) if g["bot"] in BY_KEY else None, "score": g["score"], "rated": bool(g["rated"]),
                   "reason": g["reason"], "turns": g["turns"]} for g in self.store.recent_games(player["id"])]
        r = self.rematch(player["id"])
        return {"name": player["name"], "level": player["level"], "tutorial_done": bool(player["tutorial_done"]),
                "rematch": self.bot_card(r["bot"]) if r else None,
                "rating": self.rating(player["id"]).summary(), "recent": recent}

    def leaderboard(self):
        t, rows = self._boards
        if time.time() - t > 30:
            rows = []
            for p in self.store.rated_players():
                s = self.rating(p["id"]).summary()
                rows.append({"name": p["name"], **s})
            rows.sort(key=lambda r: -r["elo"])
            self._boards = (time.time(), rows[:100])
        return self._boards[1]

    # -------------------------------------------------------------- queue ----
    def rematch(self, pid: int) -> Optional[dict]:
        """The rated game whose rematch (same bot, decks swapped) is this player's next rated game, if any."""
        results = self.store.rated_results(pid)
        last = results[-1] if results else None
        return last if last and last["pair"] and not last["swapped"] and last["bot"] in BY_KEY else None

    def next_game(self, pid: int, mode: str) -> Tuple[str, dict]:
        """(bot, deal). A rated game opens a pair; the next rated game is its rematch with the decks swapped."""
        if mode == "guided":  # the script plays the bot; the weakest bot's spec only counts the load
            return WEAKEST, {"seed": "tutorial", "swapped": False, "pair": False, "guided": True}
        if mode == "practice":
            return self.force_bot or WEAKEST, {"seed": secrets.token_hex(16), "swapped": False, "pair": False}
        r = self.rematch(pid)
        if r:
            return r["bot"], {"seed": r["pair"], "swapped": True, "pair": True}
        bot = self.force_bot or self.rating(pid).best_opponent(self.ratings)
        return bot, {"seed": secrets.token_hex(16), "swapped": False, "pair": True}

    def admit_soon(self):
        self._admit.set()

    async def admit_loop(self):
        while True:
            try:
                await asyncio.wait_for(self._admit.wait(), 2.0)
            except asyncio.TimeoutError:
                pass
            self._admit.clear()
            self.admit()

    def admit(self):
        now, changed = time.time(), False
        for pid in [p for p in self.queue if not self.sockets.get(p) and now - self.last_socket.get(p, 0) > QUEUE_AWAY]:
            del self.queue[pid]
            changed = True
        while self.queue:
            pid, entry = next(iter(self.queue.items()))
            bot, deal = entry.get("next") or self.next_game(pid, entry["mode"])
            entry["next"] = (bot, deal)  # the same choice while waiting for room
            spec = BY_KEY[bot]
            if (spec.uses_network and not self.net.ready) or self.monitor.room_for(spec) < 1:
                break  # first come, first served: nobody jumps ahead
            del self.queue[pid]
            changed = True
            game = Game(self, self.store.player(pid), bot, rated=entry["mode"] == "rated", deal=deal)
            self.games[pid] = game
            self.monitor.game_started(game.id, spec)
        if changed or self.queue:
            self.push_queue()

    def push_queue(self):
        for i, pid in enumerate(self.queue):
            self.push(pid, {"type": "queue", "place": i + 1, "of": len(self.queue), **self.status(pid)})

    def status(self, pid: Optional[int] = None) -> dict:
        spec = BY_KEY[self.next_game(pid, "rated")[0]] if pid is not None else BY_KEY["search100"]
        return {"status": {**self.monitor.status(spec), "queued": len(self.queue), "net": self.net.ready}}

    async def housekeeping(self):
        ticks = 0
        while True:
            ticks += 1
            if ticks % 60 == 0 and (self.games or self.queue):
                costs = ", ".join(f"{BY_KEY[k].name} {c.cpu:.2f}%" for k, c in self.monitor.costs.items())
                log.info("%d playing, %d waiting, load %s; processor per game: %s", len(self.games), len(self.queue),
                         {r: round(v) for r, v in self.monitor.load().items()}, costs)
            await asyncio.sleep(1.0)
            self.monitor.sample()
            now = time.time()
            for pid, g in list(self.games.items()):
                if g.leaving:
                    if now - g.left_at > LEAVE_LIMIT:
                        g.finish(None, g.leaving)  # the bot's turn is taking too long: no result
                elif not self.sockets.get(pid) and now - max(self.last_socket.get(pid, 0), g.started) > AWAY_LIMIT:
                    g.forfeit("left")
                elif g.my_move and now - g.last_move > IDLE_LIMIT:
                    g.forfeit("idle")

    # ------------------------------------------------------------ sockets ----
    def push(self, pid: int, msg: dict):
        data = json.dumps(msg)
        for ws in list(self.sockets.get(pid, ())):
            if not ws.closed:
                asyncio.ensure_future(_quiet(ws.send_str(data)))

    def ip(self, request) -> str:
        # Behind a local tunnel every visitor arrives from this PC; the tunnel says who they are.
        if request.remote in ("127.0.0.1", "::1"):
            return request.headers.get("CF-Connecting-IP", request.remote)
        return request.remote

    def allow(self, ip: str, n: int = MAX_TRIES, per: float = 60.0) -> bool:
        """At most `n` sign-up or sign-in tries a minute from one address."""
        q = self.attempts.setdefault(ip, deque())
        now = time.time()
        while q and q[0] < now - per:
            q.popleft()
        if len(q) >= n:
            return False
        q.append(now)
        if len(self.attempts) > 5000:
            self.attempts = {k: v for k, v in self.attempts.items() if v and v[-1] > now - per}
        return True


async def _quiet(coro):
    try:
        await coro
    except (ConnectionError, RuntimeError):
        pass


# ------------------------------------------------------------------- routes ----
S: web.AppKey = web.AppKey("server", Server)


def current(request):
    return request.app[S].store.by_token(request.cookies.get(COOKIE))


def _same_site(request) -> bool:
    origin = request.headers.get("Origin")
    return origin is None or origin.split("://", 1)[-1] == request.headers.get("Host")


def _signed_in(request, server, player, token):
    resp = web.json_response({"me": server.profile(player)})
    secure = request.headers.get("X-Forwarded-Proto", request.scheme) == "https"
    resp.set_cookie(COOKIE, token, max_age=3600 * 24 * 730, httponly=True, samesite="Lax", secure=secure)
    return resp


async def api_me(request):
    server, player = request.app[S], current(request)
    return web.json_response({"me": server.profile(player) if player else None, "away": request.app["away"], **server.status()})


async def api_account(request):
    server = request.app[S]
    if not _same_site(request):
        return web.json_response({"error": "Wrong site."}, status=403)
    if not server.allow(server.ip(request)):
        return web.json_response({"error": "Too many tries. Wait a minute."}, status=429)
    try:
        body = await request.json()
        if request.path.endswith("/register"):
            if body.get("level") not in LEVELS:
                raise AccountError("Pick a level.")
            player, token = server.store.register(body.get("name", ""), body["level"])
        else:
            player, token = server.store.sign_in(body.get("name", ""))
        return _signed_in(request, server, player, token)
    except AccountError as e:
        return web.json_response({"error": str(e)}, status=400)
    except (ValueError, AttributeError, TypeError):
        return web.json_response({"error": "Bad request."}, status=400)


async def api_logout(request):
    if not _same_site(request):
        return web.json_response({"error": "Wrong site."}, status=403)
    request.app[S].store.sign_out(request.cookies.get(COOKIE))
    resp = web.json_response({"ok": True})
    resp.del_cookie(COOKIE)
    return resp


async def api_leaderboard(request):
    server = request.app[S]
    bots = [server.bot_card(b.key) for b in ROSTER]
    return web.json_response({"players": server.leaderboard(), "bots": bots})


async def api_alive(_request):
    """For the GitHub page that forwards players here: may any page see that the site is up (and nothing else)."""
    return web.json_response({"ok": True}, headers={"Access-Control-Allow-Origin": "*", "Cache-Control": "no-store"})


async def api_cards(request):
    resp = web.json_response(request.app["catalogue"])
    resp.headers["Cache-Control"] = "public, max-age=3600"
    return resp


async def card_art(request):
    rel = boardview.art_path(request.match_info["art"])  # only known ids map to a file
    if rel is None:
        raise web.HTTPNotFound()
    return web.FileResponse(os.path.join(paths.PROJECT_DIR, rel), headers={"Cache-Control": "public, max-age=604800"})


async def index(_request):
    """The page, with each file's version in its address, so a browser never runs an old copy it kept."""
    with open(os.path.join(paths.STATIC_DIR, "index.html"), encoding="utf-8") as f:
        page = f.read()

    def versioned(m):
        return f"{m.group(0)}?v={os.stat(os.path.join(paths.STATIC_DIR, m.group(1))).st_mtime_ns:x}"

    page = re.sub(r"/static/([\w.]+)", versioned, page)
    return web.Response(text=page, content_type="text/html", headers={"Cache-Control": "no-cache"})


async def socket(request):
    server, player = request.app[S], current(request)
    if player is None or not _same_site(request):
        raise web.HTTPForbidden()
    ip, pid = server.ip(request), player["id"]
    if server.ip_sockets.get(ip, 0) >= MAX_SOCKETS_PER_IP or sum(server.ip_sockets.values()) >= MAX_SOCKETS:
        raise web.HTTPTooManyRequests()
    ws = web.WebSocketResponse(heartbeat=20, max_msg_size=16384)
    await ws.prepare(request)
    server.ip_sockets[ip] = server.ip_sockets.get(ip, 0) + 1
    server.sockets.setdefault(pid, set()).add(ws)
    server.last_socket[pid] = time.time()
    tokens, last = 30.0, time.time()
    try:
        game = server.games.get(pid)
        if game is not None:
            await ws.send_json(game.view())
        else:
            await ws.send_json({"type": "lobby", "me": server.profile(player), **server.status(pid)})
        if pid in server.queue:
            server.push_queue()
        async for msg in ws:
            if msg.type != WSMsgType.TEXT:
                continue
            now = time.time()
            tokens, last = min(30.0, tokens + 10 * (now - last)), now
            if tokens < 1:
                await asyncio.sleep(0.1)  # far faster than anyone plays: slow down, but lose nothing
            tokens -= 1
            try:
                m = json.loads(msg.data)
                kind = m.get("type")
            except (ValueError, AttributeError):
                continue
            game = server.games.get(pid)
            if kind == "play" and game is None and pid not in server.queue:
                mode = m.get("mode") if m.get("mode") in MODES else "practice" if m.get("tutorial") else "rated"
                server.queue[pid] = {"mode": mode, "since": now}
                server.admit_soon()
            elif kind == "unqueue":
                if server.queue.pop(pid, None) is not None:
                    server.push_queue()
                server.push(pid, {"type": "lobby", "me": server.profile(player), **server.status(pid)})
            elif kind == "pick" and game is not None:
                game.pick(m.get("id"), m.get("picks"))
            elif kind == "leave" and game is not None:
                game.forfeit("left")
            elif kind == "bug" and game is not None:
                game.report_bug()
            elif kind == "bug_text" and type(m.get("id")) is int and isinstance(m.get("text"), str) and m["text"].strip():
                saved = server.store.write_bug(m["id"], pid, m["text"].strip()[:BUG_TEXT])
                server.push(pid, {"type": "notice", "text": "Thanks! Your report is saved." if saved else "That report was already sent."})
            elif kind == "lobby" and game is None:
                fresh = server.store.player(pid)
                await ws.send_json({"type": "lobby", "me": server.profile(fresh), **server.status(pid)})
    finally:
        server.sockets.get(pid, set()).discard(ws)
        server.last_socket[pid] = time.time()
        server.ip_sockets[ip] -= 1
        if not server.ip_sockets[ip]:
            del server.ip_sockets[ip]
    return ws


@web.middleware
async def headers(request, handler):
    resp = await handler(request)
    if not isinstance(resp, web.WebSocketResponse):
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "DENY")
        if request.path.startswith("/static/"):
            resp.headers["Cache-Control"] = "no-cache"  # keep a copy, but ask whether it is still current
        resp.headers.setdefault("Referrer-Policy", "no-referrer")
        resp.headers.setdefault("Content-Security-Policy",
                                "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; connect-src 'self'")
    return resp


def make_app(args) -> web.Application:
    app = web.Application(middlewares=[headers], client_max_size=8192)

    async def start(app):
        server = app[S] = Server(Store(args.db), args.target, args.net_port, args.force_bot)
        app["catalogue"] = boardview.catalogue()
        server._refill()
        for _ in range(3):
            server.monitor.sample()
        app["tasks"] = [asyncio.create_task(t) for t in (server.net.run(), server.admit_loop(), server.housekeeping())]

    async def stop(app):
        server = app[S]
        for t in app["tasks"]:
            t.cancel()
        server.net.stop()
        server.gpu.close()
        for g in list(server.games.values()):
            g.over = True
            g.proc.terminate()
        if server._spare:
            server._spare[0].terminate()
        for socks in server.sockets.values():
            for ws in list(socks):
                await _quiet(ws.close())
        server.executor.shutdown(wait=False, cancel_futures=True)

    async def moving(app):
        # Stopping (a restart gives -Public a new link): send open pages to the fixed page, which finds the new one.
        if app["away"]:
            for pid in list(app[S].sockets):
                app[S].push(pid, {"type": "moved", "url": app["away"]})
            await asyncio.sleep(0.3)  # let the messages leave before the sockets close

    app["away"] = args.away_url
    app.on_startup.append(start)
    app.on_shutdown.append(moving)
    app.on_cleanup.append(stop)
    app.add_routes([
        web.get("/", index), web.get("/api/me", api_me), web.get("/api/alive", api_alive), web.post("/api/register", api_account), web.post("/api/signin", api_account),
        web.post("/api/logout", api_logout),
        web.get("/api/leaderboard", api_leaderboard), web.get("/api/cards", api_cards), web.get("/art/{art}.png", card_art),
        web.get("/ws", socket), web.static("/static", paths.STATIC_DIR), web.static("/sounds", os.path.join(paths.GUI_DIR, "assets", "sounds")), web.static("/fonts", os.path.join(paths.GUI_DIR, "assets", "fonts")),
    ])
    return app


def main():
    ap = argparse.ArgumentParser(description="Host the KeyForge website.")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to let other computers on your network in")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--net-port", type=int, default=6160)
    ap.add_argument("--target", type=float, default=60.0, help="highest load (%%) to fill this PC to")
    ap.add_argument("--db", default=None)
    ap.add_argument("--away-url", default=None, help="where open pages go when the site stops or can't be reached (the fixed GitHub page)")
    ap.add_argument("--force-bot", choices=list(BY_KEY), help="load tests only: everyone meets this bot")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%I:%M:%S %p")
    logging.getLogger("aiohttp.access").setLevel(logging.WARNING)
    web.run_app(make_app(args), host=args.host, port=args.port, access_log=None, print=lambda *_: log.info("open http://localhost:%d", args.port))


if __name__ == "__main__":
    mp.freeze_support()
    main()
