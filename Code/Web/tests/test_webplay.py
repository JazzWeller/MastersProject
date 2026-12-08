"""python -m unittest discover -s tests   (from Code/Web)"""

import asyncio
import hashlib
import json
import os
import random
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from webplay import boardview, guided, paths  # noqa: E402,F401
from webplay.dealing import SAS_GAP, deal  # noqa: E402
from webplay.load import MIN_SEATS, LoadMonitor  # noqa: E402
from webplay.rating import GRID, Rating, win_chance  # noqa: E402
from webplay.roster import BY_KEY, ROSTER, load_ratings  # noqa: E402
from webplay.store import AccountError, Store  # noqa: E402

from bots.heuristic_bot import HeuristicBot  # noqa: E402
from bots.random_bot import RandomBot  # noqa: E402
from keyforge.cards.decks import validate_deck  # noqa: E402
from keyforge.config import GameConfig  # noqa: E402
from keyforge.game import Game  # noqa: E402


def new_game(seed):
    (d1, _), (d2, _) = deal(random.Random(seed))  # the website's real decks
    return Game(GameConfig(decks=(d1, d2), seed=seed, max_turns=200))


def walk(x):
    if isinstance(x, dict):
        for k, v in x.items():
            yield k, v
            yield from walk(v)
    elif isinstance(x, list):
        for v in x:
            yield None, v
            yield from walk(v)


class Hidden(unittest.TestCase):
    def test_no_hidden_card_ids_or_names(self):
        """Over whole games: nothing sent to player 1 carries the id of a card player 1 may not see."""
        for seed in range(12):
            g, bots = new_game(seed), {1: HeuristicBot(seed=seed), 2: RandomBot(seed=seed)}
            sent = 0
            while not g.is_over:
                opp, me = g.players[2], g.players[1]
                hidden = {c.instance_id for c in opp.deck.cards() + opp.archive.cards() + me.deck.cards()}
                if 1 not in opp.hand_revealed_to:
                    hidden |= {c.instance_id for c in opp.hand.cards()}
                d = boardview.decision(g, 1)
                asked = {o["iid"] for o in d["options"] if "iid" in o} if d else set()
                msg = {"board": boardview.board(g, 1)}
                ids = {v for k, v in walk(msg) if k == "iid"} | {int(i) for i in msg["board"]["upgrades"]}
                self.assertFalse(ids & hidden)
                # A decision may name a hidden card only if the rules are asking this player to look at it.
                if d and d["kind"] == "CHOOSE_ACTION":
                    self.assertFalse(asked & hidden)
                json.dumps([msg, d])
                if sent:  # what happened since: no card hidden both before and after, and no opponent's draws
                    moves = boardview.events(g, 1, start, shown | boardview.visible_ids(msg["board"]))
                    json.dumps(moves)
                    for e in moves:
                        ids = set(e.get("iids", ())) | {v for k, v in e.items() if k.endswith("iid")}
                        self.assertFalse(ids & hidden & hidden_before, e)
                        self.assertFalse(e["k"] == "draw" and e["player"] == "opp" and e.get("iids"), e)
                start, shown, hidden_before = len(g.log.events), boardview.visible_ids(msg["board"]), hidden
                g.submit(bots[g.pending_decision.player].decide(g.view_for(g.pending_decision.player), g.pending_decision))
                sent += 1
            self.assertGreater(sent, 50)

    def test_log_hides_opponent_draws_and_archives(self):
        for seed in range(12):
            g, bot = new_game(seed), HeuristicBot(seed=seed)
            while not g.is_over:
                g.submit(bot.decide(g.view_for(g.pending_decision.player), g.pending_decision))
            lines = boardview.log_lines(g, 1, 0)
            visible = [e for e in g.log.events if 1 in e.visible_to]
            self.assertLessEqual(len(lines), len(visible))
            self.assertNotIn("iids", json.dumps(lines))

    def test_bad_picks_are_refused(self):
        g = new_game(1)
        g.submit(False) if g.pending_decision.kind.name == "MULLIGAN" else None
        n = len(g.pending_decision.options)
        for bad in (None, "0", [], [-1], [n], [0, 0], [True], [0.0], {"0": 1}, list(range(n + 1))):
            with self.assertRaises(ValueError):
                boardview.decode(g, bad)
        boardview.decode(g, [0])

    def test_art_only_serves_known_cards(self):
        cat = boardview.catalogue()
        self.assertEqual(len(cat), 370)
        for c in cat.values():
            self.assertTrue(os.path.exists(os.path.join(paths.PROJECT_DIR, boardview.art_path(c["art"]))))
        for bad in ("..", "../server", "c999", ""):
            self.assertIsNone(boardview.art_path(bad))


class Dealing(unittest.TestCase):
    def test_two_different_real_decks_of_similar_sas(self):
        seen = set()
        for seed in range(500):
            (d1, s1), (d2, s2) = deal(random.Random(seed))
            self.assertNotEqual(d1.name, d2.name)
            self.assertLessEqual(abs(s1 - s2), SAS_GAP)
            self.assertEqual(validate_deck(d1) + validate_deck(d2), [])
            seen.update((d1.name, d2.name))
        self.assertGreater(len(seen), 500)  # spread over the list, not a few favourites

    def test_same_seed_same_deal(self):
        a, b = deal(random.Random("x")), deal(random.Random("x"))
        self.assertEqual([d.name for d, _ in a], [d.name for d, _ in b])


class Tutorial(unittest.TestCase):
    """The guided game (webplay/guided.py) must play out exactly as its script says."""

    def play(self, picks_for=None):
        g, bot, guide = guided.new_game(), guided.ScriptedBot(), guided.Guide()
        seen = []
        while not g.is_over:
            d = g.pending_decision
            if d.player == guided.BOT:
                g.submit(bot.choose(g, guided.BOT))
                continue
            sent = boardview.decision(g, guided.PLAYER)
            sent["guide"] = guide.payload(d)
            json.dumps(sent)
            seen.append(sent)
            pick = (picks_for or (lambda s: s["guide"]["allow"][:1]))(sent)
            g.submit(boardview.decode(g, pick))
            guide.record(d, pick)
        return g, bot, guide, seen

    def test_the_script_wins_on_turn_10(self):
        g, bot, guide, seen = self.play()
        self.assertEqual(g.result, {"winner": guided.PLAYER, "turns": 10, "reason": "3 keys"})
        self.assertTrue(guide.done)
        self.assertEqual(bot.i, len(guided.BOT_SCRIPT))
        self.assertEqual(g.players[guided.BOT].keys, 0)
        for s in seen:  # every step allows something, and the flank is the player's choice
            self.assertTrue(s["guide"]["allow"])
            if s["kind"] == "CHOOSE_FLANK":
                self.assertEqual(len(s["guide"]["allow"]), 2)

    def test_either_flank_and_any_order_within_a_step(self):
        g, *_ = self.play(lambda s: s["guide"]["allow"][-1:])
        self.assertEqual(g.result["winner"], guided.PLAYER)

    def test_only_the_guided_move_is_allowed(self):
        g, guide = guided.new_game(), guided.Guide()
        d = g.pending_decision
        self.assertEqual(d.kind.name, "MULLIGAN")
        self.assertEqual([d.options[i] for i in guide.allowed(d)], [False])  # keep, never a mulligan


class Ratings(unittest.TestCase):
    BOTS = {"a": -800.0, "b": -300.0, "c": 0.0, "d": 250.0, "e": 400.0}

    def test_wins_raise_and_losses_lower(self):
        r = Rating("intermediate")
        start, sd = r.elo, r.sd
        r.update(0, 1.0)
        self.assertGreater(r.elo, start)
        self.assertLess(r.sd, sd)
        s = Rating("intermediate")
        s.update(0, 0.0)
        self.assertLess(s.elo, start)

    def test_picks_the_most_informative_bot(self):
        self.assertEqual(Rating("beginner").best_opponent(self.BOTS), "c")
        self.assertEqual(Rating("intermediate").best_opponent(self.BOTS), "d")
        r = Rating("advanced")
        for _ in range(10):
            r.update(self.BOTS["e"], 1.0)
        self.assertEqual(r.best_opponent(self.BOTS), "e")
        r = Rating("beginner")
        for _ in range(10):
            r.update(self.BOTS["b"], 0.0)
        self.assertEqual(r.best_opponent(self.BOTS), "a")

    def test_finds_true_strength(self):
        rng = random.Random(4)
        for true in (-500, 0, 350):
            errs = []
            for _ in range(20):
                r = Rating("intermediate")
                for _ in range(30):
                    k = r.best_opponent(self.BOTS)
                    r.update(self.BOTS[k], float(rng.random() < win_chance(true, self.BOTS[k])))
                errs.append(r.elo - true)
            self.assertLess(abs(sum(errs) / len(errs)), 90, true)

    def test_long_streaks_stay_finite(self):
        for score in (0.0, 1.0):
            r = Rating("advanced")
            for _ in range(300):
                r.update(400, score)
            self.assertTrue(GRID[0] <= r.elo <= GRID[-1])
            self.assertAlmostEqual(float(r.p.sum()), 1.0)

    def test_zero_is_heuristic_bot(self):
        self.assertEqual(load_ratings()["heuristic"], 0.0)
        self.assertEqual({lv: Rating(lv).summary()["elo"] for lv in ("beginner", "intermediate", "advanced")},
                         {"beginner": 0, "intermediate": 200, "advanced": 400})

    def test_a_rematch_reads_the_pair_together(self):
        """Winning with both decks can't be deck luck, so a pair won twice says more than two unrelated wins;
        a split pair against an equal bot is what equal players get, so it leaves the guess where it was."""
        pair = [{"bot_elo": 0.0, "score": 1.0, "pair": "x", "swapped": False}, {"bot_elo": 0.0, "score": 1.0, "pair": "x", "swapped": True}]
        apart = [(0.0, 1.0), (0.0, 1.0)]
        self.assertGreater(Rating.replay("beginner", pair).elo, Rating.replay("beginner", apart).elo)
        split = [dict(pair[0]), dict(pair[1], score=0.0)]
        self.assertAlmostEqual(Rating.replay("beginner", split).elo, 0.0, delta=1)
        # A pair left after its first game counts as that one game.
        lone = Rating.replay("beginner", [pair[0], (0.0, 0.0)])
        two = Rating.replay("beginner", [(0.0, 1.0), (0.0, 0.0)])
        self.assertAlmostEqual(lone.elo, two.elo, delta=1)
        self.assertEqual(lone.games, 2)

    def test_win_chance_is_the_elo_curve(self):
        for gap in (0, 100, 300):
            self.assertAlmostEqual(float(win_chance(gap, 0.0)), 1 / (1 + 10 ** (-gap / 400)), delta=0.02)

    def test_roster_is_rated(self):
        self.assertEqual(set(load_ratings()), {b.key for b in ROSTER})


class Accounts(unittest.TestCase):
    def setUp(self):
        self.s = Store(os.path.join(tempfile.mkdtemp(), "t.sqlite3"))

    def test_name_alone_signs_in(self):
        p, first = self.s.register("  Ann   Lee ", "beginner")
        self.assertEqual(p["name"], "Ann Lee")
        with self.assertRaises(AccountError):
            self.s.register("ann lee", "advanced")
        with self.assertRaises(AccountError):
            self.s.sign_in("Nobody Here")
        again, second = self.s.sign_in("ANN  LEE")
        self.assertEqual(again["id"], p["id"])
        for token in (first, second):  # both devices stay signed in
            self.assertEqual(self.s.by_token(token)["id"], p["id"])
        self.s.sign_out(first)
        self.assertIsNone(self.s.by_token(first))
        self.assertIsNotNone(self.s.by_token(second))
        self.assertIsNone(self.s.by_token(None))

    def test_players_from_before_keep_their_games_and_stay_signed_in(self):
        path = os.path.join(tempfile.mkdtemp(), "old.sqlite3")
        s = Store(path)
        s._write("INSERT INTO players (name, name_key, token_hash, code_hash, level, created) VALUES ('Old','old',?,'x','beginner',0)",
                 hashlib.sha256(b"oldtoken").hexdigest())
        s.add_game(1, "heuristic", 0.0, 1.0, True, "3 keys", 20, 0)
        s._write("DROP TABLE sessions")
        s = Store(path)
        self.assertEqual(s.by_token("oldtoken")["name"], "Old")
        self.assertEqual(s.sign_in("old")[0]["id"], 1)
        self.assertEqual(s.rated_results(1), [{"bot": "heuristic", "bot_elo": 0.0, "score": 1.0, "pair": None, "swapped": False}])

    def test_old_databases_gain_the_rematch_columns(self):
        import sqlite3
        path = os.path.join(tempfile.mkdtemp(), "older.sqlite3")
        db = sqlite3.connect(path)
        db.executescript("""CREATE TABLE games (id INTEGER PRIMARY KEY, player_id INTEGER NOT NULL, bot TEXT NOT NULL, bot_elo REAL NOT NULL,
            score REAL, rated INTEGER NOT NULL, reason TEXT NOT NULL, turns INTEGER NOT NULL, started REAL NOT NULL, ended REAL NOT NULL, record BLOB);
            INSERT INTO games VALUES (1, 1, 'policy', 223.7, 0.0, 1, '3 keys', 20, 0, 0, NULL);""")
        db.commit()
        db.close()
        s = Store(path)
        s.add_game(1, "heuristic", 0.0, 1.0, True, "3 keys", 20, 0, deal="d", swapped=False, keys=[3, 1])
        self.assertEqual([(r["pair"], r["swapped"]) for r in s.rated_results(1)], [(None, False), ("d", False)])

    def test_tutorial_attempts_are_recorded(self):
        p, _ = self.s.register("Cat", "beginner")
        left = self.s.start_tutorial(p["id"])
        self.s.end_tutorial(left, 4, 12, 3, "left", False)
        self.s.start_tutorial(p["id"])  # the server stopped mid-way: no end
        rows = self.s.tutorials(p["id"])
        self.assertEqual([(r["step"], r["steps"], r["turns"], r["reason"], r["finished"]) for r in rows],
                         [(4, 12, 3, "left", 0), (0, None, 0, None, 0)])
        self.assertIsNone(rows[1]["ended"])

    def test_the_server_tracks_the_furthest_tutorial_step(self):
        import server
        from unittest import mock
        p, _ = self.s.register("Dee", "beginner")
        fake = mock.MagicMock(store=self.s, games={})
        g = object.__new__(server.Game)
        g.server, g.player, g.rated, g.deal, g.guided = fake, p, False, {"swapped": False, "pair": False}, True
        g.id, g.started, g.turn, g.over, g.log, g.state, g.proc, g.decks = "x", 0, 0, False, [], None, None, None
        g.guide_step, g.guide_steps, g.tutorial_id = 0, None, self.s.start_tutorial(p["id"])
        g.config, g.choices = None, []
        g.leaving, g.left_at = None, 0.0
        updates = [{"turn": t, "decision": {"guide": {"step": st, "of": 12}} if st else None, "log": [], "events": [],
                    "board": None, "bot_thinking": False} for t, st in ((1, 1), (2, 3), (2, None), (3, 2))]
        g.conn = mock.MagicMock()
        g.conn.recv.side_effect = [("update", u) for u in updates] + [EOFError()]
        fake.executor = None
        asyncio.run(g._run())  # ends as if the process died
        r = self.s.tutorials(p["id"])[0]
        self.assertEqual((r["step"], r["steps"], r["turns"], r["reason"], r["finished"]), (3, 12, 3, "crash", 0))
        self.assertFalse(self.s.player(p["id"])["tutorial_done"])

    def test_a_bug_report_stops_the_game_unrated_and_keeps_a_replayable_record(self):
        import server
        import zlib
        from unittest import mock
        from keyforge.replay import config_from_dict, config_to_dict, replay
        p, _ = self.s.register("Eve", "beginner")
        g0, bots = new_game(7), {1: HeuristicBot(seed=7), 2: RandomBot(seed=7)}
        msgs, sent = [("config", json.loads(json.dumps(config_to_dict(g0.config))))], 0
        for _ in range(40):  # the updates game_proc sends: each carries the choices made since the last
            g0.submit(bots[g0.pending_decision.player].decide(g0.view_for(g0.pending_decision.player), g0.pending_decision))
            msgs.append(("update", {"turn": g0.turn_number, "decision": boardview.decision(g0, 1), "log": boardview.log_lines(g0, 1, 0)[-1:],
                                    "events": [], "board": boardview.board(g0, 1), "bot_thinking": False,
                                    "choices": json.loads(json.dumps(g0.choice_record[sent:]))}))
            sent = len(g0.choice_record)
        fake = mock.MagicMock(store=self.s, games={}, ratings={"heuristic": 0.0})
        fake.rating.return_value.summary.return_value = {}
        fake.rematch.return_value = None
        g = object.__new__(server.Game)
        g.server, g.player, g.spec, g.rated, g.guided = fake, p, BY_KEY["heuristic"], True, False
        g.deal = {"seed": "abc", "swapped": False, "pair": True}
        g.id, g.started, g.turn, g.over, g.log, g.state, g.proc, g.decks = "x", 0, 0, False, [], None, None, None
        g.config, g.choices, g.guide_step, g.guide_steps, g.tutorial_id = None, [], 0, None, None
        g.leaving, g.left_at = None, 0.0
        g.conn = mock.MagicMock()
        g.conn.recv.side_effect = msgs + [EOFError()]
        fake.executor = None
        with mock.patch.object(server.Game, "finish", lambda *a, **k: None):
            asyncio.run(g._run())  # takes in the updates, then the pipe closes
        g.report_bug()
        self.assertTrue(g.over)
        self.assertEqual(self.s.rated_results(p["id"]), [])  # no Elo change, and no rematch owed
        game_row = self.s.recent_games(p["id"])[0]
        self.assertEqual((game_row["score"], game_row["rated"], game_row["reason"]), (None, 0, "bug"))
        over = fake.push.call_args[0][1]
        self.assertEqual((over["type"], over["reason"], over["rated"]), ("over", "bug", False))
        bug = self.s.bugs()[0]
        self.assertEqual((bug["id"], bug["mode"], bug["bot"], bug["name"], bug["turn"]), (over["bug"], "rated", "heuristic", "Eve", g0.turn_number))
        rec = json.loads(zlib.decompress(bug["record"]))
        again = replay(config_from_dict(rec["config"]), rec["choices"])
        self.assertEqual(again.choice_record, g0.choice_record)
        self.assertEqual(boardview.board(again, 1), json.loads(bug["state"])["board"])
        # The description: only by its reporter, and once.
        q, _ = self.s.register("Mal", "beginner")
        self.assertFalse(self.s.write_bug(bug["id"], q["id"], "not mine"))
        self.assertTrue(self.s.write_bug(bug["id"], p["id"], "Ember Imp let them play a fourth card"))
        self.assertFalse(self.s.write_bug(bug["id"], p["id"], "again"))
        self.assertEqual(self.s.bugs()[0]["text"], "Ember Imp let them play a fourth card")

    def test_bad_names(self):
        for bad in ("", "ab", "x" * 21, "<b>hi</b>", "a\nb;--", "'; DROP", None, {"a": 1}):
            with self.assertRaises(AccountError):
                self.s.register(bad, "beginner")

    def test_only_rated_games_count(self):
        p, _ = self.s.register("Bob", "beginner")
        self.s.add_game(p["id"], "heuristic", 0.0, 1.0, True, "3 keys", 20, 0)
        self.s.add_game(p["id"], "random", -900.0, 0.0, False, "3 keys", 20, 0)
        self.s.add_game(p["id"], "heuristic", 0.0, None, False, "left", 2, 0)
        self.assertEqual(self.s.rated_results(p["id"]), [{"bot": "heuristic", "bot_elo": 0.0, "score": 1.0, "pair": None, "swapped": False}])
        self.assertEqual(len(self.s.recent_games(p["id"])), 3)


class Leaving(unittest.TestCase):
    """A player who leaves has their turn ended; the bot plays its next turn; only a bot win in it counts."""

    def at_players_turn(self, seed, turns):
        """A game of two heuristic bots, stopped at player 1's first decision on or after `turns` turns."""
        from webplay.game_proc import PLAYER
        g, bots = new_game(seed), {1: HeuristicBot(seed=seed), 2: HeuristicBot(seed=seed + 1)}
        while not g.is_over and not (g.pending_decision.player == PLAYER and g.turn_number >= turns):
            d = g.pending_decision
            g.submit(bots[d.player].decide(g.view_for(d.player), d))
        self.assertFalse(g.is_over)
        return g, lambda d: bots[2].decide(g.view_for(2), d)

    def test_the_bots_next_turn_is_played_and_then_it_stops(self):
        from webplay.game_proc import play_out_leave
        g, bot = self.at_players_turn(3, 6)
        start, keys = g.turn_number, g.players[1].keys
        self.assertFalse(play_out_leave(g, bot))
        self.assertFalse(g.is_over)
        self.assertEqual(g.turn_number, start + 2)  # theirs ended with nothing done, the bot's was played, theirs is next
        self.assertEqual(g.players[1].keys, keys)

    def test_a_bot_that_forges_its_third_key_wins_and_it_counts(self):
        from webplay.game_proc import BOT, play_out_leave
        g, bot = self.at_players_turn(3, 6)
        g.players[BOT].keys, g.players[BOT].aember = 2, 30  # it forges at the start of its next turn
        self.assertTrue(play_out_leave(g, bot))
        self.assertTrue(g.is_over)
        self.assertEqual(g.result["winner"], BOT)

    def test_leaving_when_the_player_would_win_anyway_is_not_a_loss(self):
        from webplay.game_proc import BOT, PLAYER, play_out_leave
        g, bot = self.at_players_turn(3, 6)
        g.players[PLAYER].keys, g.players[BOT].keys = 2, 0
        g.players[PLAYER].aember = 0
        self.assertFalse(play_out_leave(g, bot))

    def test_leaving_at_the_very_start_works(self):
        from webplay.game_proc import PLAYER, play_out_leave
        g = new_game(5)
        bots = {1: HeuristicBot(seed=5), 2: HeuristicBot(seed=6)}
        while g.pending_decision.player != PLAYER:  # if the bot goes first, its opening decisions
            d = g.pending_decision
            g.submit(bots[2].decide(g.view_for(2), d))
        self.assertFalse(play_out_leave(g, lambda d: bots[2].decide(g.view_for(2), d)))


class Load(unittest.TestCase):
    def setUp(self):
        self.now = 1000.0
        self.m = LoadMonitor(60.0, None, clock=lambda: self.now)
        self.m._ram = 0.2
        self.spec = BY_KEY["search100"]

    def settle(self, cpu, gpu=5, ram=40):
        for _ in range(61):
            self.now += 1
            self.m.record(cpu, gpu, ram)

    def admit_all(self):
        n = 0
        while self.m.room_for(self.spec) > 0:
            self.m.game_started(f"g{self.now}-{n}", self.spec)
            n += 1
            self.assertLess(n, 1000)
        return n

    def test_idle_pc_fills_to_the_target_and_no_further(self):
        self.settle(1)
        n = self.admit_all()
        self.assertTrue(16 <= n <= 19, n)  # (60 - 1) / 3.1
        self.assertLessEqual(self.m.projected()["cpu"], 60.0)
        # The load it predicted arrives: still no room.
        self.settle(1 + 3.1 * n)
        self.assertEqual(self.m.room_for(self.spec), 0)

    def test_other_programs_use_up_room(self):
        self.settle(40)
        self.assertTrue(6 <= self.admit_all() <= 7)  # (60 - 40) / 3.1

    def test_any_resource_can_be_the_limit(self):
        self.settle(1, gpu=70)
        self.assertEqual(self.admit_all(), MIN_SEATS)
        self.settle(1, gpu=5, ram=59.9)
        self.assertEqual(self.admit_all(), 0)  # the five seats are already taken

    def test_five_seats_however_busy_the_pc_is(self):
        self.settle(95, gpu=95, ram=95)
        self.assertEqual(self.admit_all(), MIN_SEATS)
        self.m.game_ended(next(iter(self.m.games)))
        self.assertEqual(self.m.room_for(self.spec), 1)

    def test_limit_rises_as_games_prove_cheaper(self):
        self.settle(1)
        before = self.m.room_for(self.spec)
        self.m.cost(self.spec).add(3600, 0.5, 0.1, 0.2)
        self.assertGreater(self.m.room_for(self.spec), 2 * before)

    def test_an_ended_game_frees_its_place(self):
        self.settle(1)
        self.admit_all()
        self.m.game_ended(next(iter(self.m.games)))
        self.assertEqual(self.m.room_for(self.spec), 1)

    def test_turnover_is_not_counted_twice(self):
        """Every game on a full PC ends. Once the load has really dropped (10 s), the places are free again, even
        though the one-minute average still holds the old games."""
        self.settle(1)
        n = self.admit_all()
        self.settle(1 + 3.1 * n)
        for gid in list(self.m.games):
            self.m.game_ended(gid)
        for _ in range(11):
            self.now += 1
            self.m.record(1, 5, 40)
        self.assertGreater(self.m.load()["cpu"], 40)
        self.assertIn(self.admit_all(), (n - 1, n, n + 1))


if __name__ == "__main__":
    unittest.main()
