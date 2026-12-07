"""One game, in its own process, talking to the website over a pipe.

In:  ("start", {...}) once, then ("pick", decision id, [option numbers]), ("leave", reason), ("quit",)
Out: ("ready",), ("config", {...}), ("update", {...}), ("bad", text), ("report", {cpu, evals, rss}), ("over", {...}), ("crash", text)

Every update is the player's own view only (webplay/boardview.py). A spare process is started ahead of time, so
imports are done before anyone waits on them.
"""

from __future__ import annotations

import random
import threading
import time
import traceback

PLAYER, BOT = 1, 2
MAX_TURNS = 200  # as in the calibration


def leaver_choice(d):
    """What a player who has left does at a decision: end the turn if they can, else the first legal thing."""
    from keyforge.actions import EndTurn
    from keyforge.enums import DecisionKind

    for opt in d.options:
        if isinstance(opt, EndTurn):
            return opt
    if d.kind == DecisionKind.ORDER_EFFECTS:
        return list(d.options)
    if d.kind == DecisionKind.CHOOSE_CARDS:
        return list(d.options[:d.min_n])
    return d.options[0]


def play_out_leave(game, bot_choose, max_steps: int = 20000) -> bool:
    """The player left at a decision of theirs: their turn ends there, doing nothing more (they pick the first house if the
    turn hadn't begun), the bot plays its next turn in full, and play stops when the player's turn would come again.
    Anything the player is asked meanwhile gets `leaver_choice`. True if the bot won; False otherwise, including a game
    that ran on without ending."""
    start = game.turn_number
    for _ in range(max_steps):
        if game.is_over:
            break
        d = game.pending_decision
        if d.player == BOT:
            game.submit(bot_choose(d))
        elif game.turn_number >= start + 2:  # past the bot's turn: their next turn is not counted
            break
        else:
            game.submit(leaver_choice(d))
    return game.is_over and game.result.get("winner") == BOT


def run(conn) -> None:
    try:
        _run(conn)
    except (EOFError, BrokenPipeError, ConnectionResetError):
        pass  # the website is gone
    except Exception:  # noqa: BLE001 -- reported to the website, which voids the game
        try:
            conn.send(("crash", traceback.format_exc()))
        except OSError:
            pass


def _run(conn) -> None:
    import psutil

    from . import boardview, paths  # noqa: F401
    from .roster import BY_KEY, Bot, CountingClient
    import agent.agents.search_agent  # noqa: F401 -- warm the imports
    import agent.agents.net_agent  # noqa: F401
    from keyforge.cards.decks import Deck

    from .dealing import CREDIT, deal
    from keyforge.config import GameConfig
    from keyforge.game import Game
    from keyforge import vm

    # The compiled engine too, now, not when the first game starts: loaded later, it would be checked against the
    # source on disk while the source modules already in memory may be older (an engine edit while this spare
    # waited mixed the two and crashed games: "steps has no attribute add_to_pool").
    vm.load_compiled()

    lock = threading.Lock()

    def send(*msg):
        with lock:
            conn.send(msg)

    send("ready")
    msg = conn.recv()
    if msg[0] != "start":
        return
    job = msg[1]
    spec = BY_KEY[job["bot"]]
    client = CountingClient(job["port"], job["authkey"]) if spec.uses_network else None
    guide = None
    if job.get("guided"):  # the tutorial: set cards, a scripted bot, and only the guided moves allowed
        from . import guided

        game, bot, guide = guided.new_game(), guided.ScriptedBot(), guided.Guide()
    else:
        # Both games of a pair deal the same two decks from the seed; the rematch swaps them, and the other side starts.
        rng = random.Random(job["seed"])
        mine, theirs = deal(rng)  # (deck, SAS) each
        first = rng.choice((PLAYER, BOT))
        if job.get("swapped"):
            mine, theirs, first = theirs, mine, PLAYER + BOT - first
            rng = random.Random(job["seed"] + ":rematch")  # its own shuffles and bot choices
        game = Game(GameConfig(decks=(Deck(name="Your deck", pods=mine[0].pods), Deck(name="Bot's deck", pods=theirs[0].pods)),
                               seed=rng.randrange(1, 2**31), max_turns=MAX_TURNS, first_player=first))
        bot = Bot(spec, rng.randrange(2**31), client)
    proc = psutil.Process()

    def report_loop():
        while True:
            time.sleep(5)
            t = proc.cpu_times()
            try:
                send("report", {"cpu": t.user + t.system, "evals": client.evaluations if client else 0, "rss": proc.memory_info().rss})
            except OSError:
                return

    threading.Thread(target=report_loop, daemon=True).start()

    # The game's config and every choice, so the website holds a replayable record (gui.history's format) without
    # asking: a bug report stores it even while the bot thinks, or after this process crashed.
    from keyforge.replay import config_to_dict

    send("config", config_to_dict(game.config))
    seen, shown, choices = 0, set(), 0  # log events already sent; ids the player could see after the last update; choices sent

    def update():
        nonlocal seen, shown, choices
        lines, board = boardview.log_lines(game, PLAYER, seen), boardview.board(game, PLAYER)
        now = boardview.visible_ids(board)
        moves = boardview.events(game, PLAYER, seen, shown | now)
        seen, shown = len(game.log.events), now
        d = game.pending_decision
        decision = boardview.decision(game, PLAYER)
        if decision is not None and guide is not None:
            decision["guide"] = guide.payload(d)
        send("update", {"board": board, "events": moves, "decision": decision, "log": lines,
                        "bot_thinking": not game.is_over and d is not None and d.player == BOT,
                        "turn": game.turn_number, "choices": game.choice_record[choices:]})
        choices = len(game.choice_record)

    if guide is not None:  # the tutorial's decks are made up: no names, ratings or source to show
        send("decks", boardview.decks(game, PLAYER))
    else:
        send("decks", {**boardview.decks(game, PLAYER), "credit": CREDIT,
                       "names": {"me": {"name": mine[0].name, "sas": mine[1]}, "opp": {"name": theirs[0].name, "sas": theirs[1]}}})
    update()
    left = None  # why the player left ("left", "idle"), once they have
    while not game.is_over:
        d = game.pending_decision
        if d.player == BOT:
            game.submit(bot.choose(game, BOT))
            update()
            continue
        msg = conn.recv()
        if msg[0] == "quit":
            return
        if msg[0] == "leave":  # a loss only if the bot wins its next turn; nothing more is sent to the page
            left = msg[1]
            play_out_leave(game, lambda dec: bot.choose(game, BOT))
            break
        _, did, picks = msg
        if did != len(game.choice_record):
            continue  # a late or repeated click: that decision is already answered
        try:
            d = game.pending_decision
            if guide is not None and (not isinstance(picks, list) or not set(picks) <= set(guide.allowed(d))):
                raise ValueError("follow the guide")
            choice = boardview.decode(game, picks)
            game.submit(choice)
        except ValueError as e:
            send("bad", str(e))
            continue
        if guide is not None:
            guide.record(d, picks)
        update()
    from gui.history import encode_record

    winner = game.result.get("winner") if game.is_over else None
    if left:
        score, reason = (0.0 if winner == BOT else None), left
    else:
        score, reason = 0.5 if winner is None else float(winner == PLAYER), game.result.get("reason", "")
    send("over", {"score": score, "reason": reason,
                  "turns": game.turn_number, "keys": [game.players[PLAYER].keys, game.players[BOT].keys],
                  "record": None if guide else encode_record(game.config, game.choice_record)})
