"""The tutorial: a real game with set cards, a scripted opponent, and a guide for every move.

Both decks are fixed and stacked, so every card arrives when the script expects it. The bot plays `BOT_SCRIPT`;
the player is guided through `STEPS`, and only the moves a step asks for are allowed (the page dims the rest and
`Guide.allowed` refuses them here too). Where a creature joins the line is left to the player: that never matters
in this game. The player forges their third key at the start of turn 10 and wins.

`tests/test_webplay.py` (`Tutorial`) plays the whole script, so a change to the cards or the engine that breaks it
fails there, not in front of a beginner.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, List, Sequence, Tuple

from . import paths  # noqa: F401 -- import path
from keyforge.actions import DiscardCard, EndTurn, Fight, PlayCard, Reap, UseAction
from keyforge.cards.card import Card
from keyforge.cards.decks import Deck
from keyforge.config import GameConfig
from keyforge.enums import DecisionKind, House
from keyforge.game import Game

PLAYER, BOT = 1, 2

YOUR_DECK = Deck(name="Your deck", pods={
    House.UNTAMED: ["Dust Pixie", "Snufflegator", "Dew Faerie", "Fuzzy Gruen", "Fertility Chant", "Ancient Bear", "Halacor",
                    "Mighty Tiger", "Niffle Ape", "Vigor", "Regrowth", "Flaxia"],
    House.SANCTUM: ["Virtuous Works", "Champion Anaphiel", "Raiding Knight", "Sequis", "Bulwark", "Grey Monk", "Francus",
                    "Staunch Knight", "Cleansing Wave", "Terms of Redress", "Inspiration", "Clear Mind"],
    House.SHADOWS: ["Urchin", "Magda the Rat", "Nerve Blast", "Umbra", "Noddy the Thief", "Silvertooth", "Dodger",
                    "Routine Job", "Ghostly Hand", "Bait and Switch", "Seeker Needle", "Mooncurser"],
})
BOT_DECK = Deck(name="Bot's deck", pods={
    House.BROBNAR: ["Troll", "Headhunter", "Punch", "Krump", "Bumpsy", "Firespitter", "Smith", "Anger", "Valdr", "Mugwump",
                    "Cannon", "Lava Ball"],
    House.DIS: ["Shaffles", "Pit Demon", "Dust Imp", "Charette", "Tocsin", "Shooler", "The Terror", "Mind Barb", "Hand of Dis",
                "Gongoozle", "Snudge", "Eater of the Dead"],
    House.LOGOS: ["Doc Bookton", "Dextre", "Brain Eater", "Mother", "Titan Mechanic", "Batdrone", "Labwork", "Library of Babble",
                  "Phase Shift", "Twin Bolt Emission", "Neuro Syphon", "Foggify"],
})
# The top of each deck, in the order it is drawn. The bot goes first: 7 cards, then 1 more after turns 3, 5 and 7.
# The player: 6 cards, then 3, 1, 1 and 2 at the ends of turns 2, 4, 6 and 8.
TOP = {
    BOT: ["Troll", "Shaffles", "Headhunter", "Punch", "Doc Bookton", "Labwork", "Mother", "Dextre", "Brain Eater", "Titan Mechanic"],
    PLAYER: ["Dust Pixie", "Snufflegator", "Dew Faerie", "Urchin", "Virtuous Works", "Champion Anaphiel",
             "Fuzzy Gruen", "Magda the Rat", "Raiding Knight", "Fertility Chant", "Sequis", "Bulwark", "Umbra"],
}

# A move: ("keep",) ("house", name) ("play"|"reap"|"fight"|"action"|"discard", card) ("end",) ("flank", side or None)
# ("card", name) for one card of a CHOOSE_CARDS decision.
BOT_SCRIPT: List[Tuple] = [
    ("keep",),
    ("house", "Brobnar"), ("play", "Troll"), ("end",),  # turn 1: the first turn allows one card
    ("house", "Dis"), ("play", "Shaffles"), ("flank", "right"), ("end",),  # turn 3: Shaffles takes 1 from the player at the end
    ("house", "Brobnar"), ("fight", "Troll"), ("card", "Dew Faerie"), ("play", "Headhunter"), ("flank", "right"), ("end",),  # 5
    ("house", "Brobnar"), ("reap", "Troll"), ("reap", "Headhunter"), ("play", "Punch"), ("card", "Dew Faerie"), ("end",),  # 7
    ("house", "Brobnar"), ("reap", "Troll"), ("reap", "Headhunter"), ("end",),  # turn 9: 5 Æmber, one short of a key
]


@dataclass(frozen=True)
class Step:
    say: Sequence[str]  # pages, read one at a time; fixed text, may hold <b>
    task: str  # what to do, shown above the table
    todo: Sequence[Tuple]  # the moves this step allows, in any order; it ends when all are made


STEPS: List[Step] = [
    Step([
        "<b>Welcome to KeyForge!</b> This is a real game against a bot, but the cards are set and I'll guide every move. "
        "Only the move I ask for can be clicked.",
        "<b>The goal:</b> be the first to forge <b>3 keys</b>. A key costs <b>6 Æmber</b> (say \"amber\"). "
        "It's forged by itself at the start of your turn, if you have 6 by then.",
        "Your Æmber and keys are on your bar, just above your hand. Your opponent's are on the bar at the top.",
        "These are your first 6 cards. Your opponent goes first, so they got 7. You may swap your hand once for a new one "
        "with one card fewer (a <b>mulligan</b>). This hand is good, so keep it.",
    ], "Click \"Keep this hand\".", [("keep",)]),
    Step([
        "Your opponent went first. On the first turn of a game, the first player may play only <b>one card</b>. "
        "They played <b>Troll</b>, a big creature with 8 power.",
        "Now it's your turn. Each turn starts by <b>choosing one of your deck's three houses</b>. This turn you can only "
        "play and use cards of that house. The symbol in a card's top left corner shows its house.",
        "Your hand has 3 Untamed cards, 2 Sanctum and 1 Shadows. Cards cost nothing to play, so pick the house that lets "
        "you do the most.",
    ], "Choose Untamed.", [("house", "Untamed")]),
    Step([
        "Some cards show Æmber symbols under the house symbol: playing the card gives you that much Æmber "
        "(its <b>Æmber bonus</b>). Dust Pixie gives 2.",
    ], "Click Dust Pixie in your hand, then Play.", [("play", "Dust Pixie")]),
    Step([
        "Dust Pixie is a <b>creature</b>. Creatures stay in play, in a line called your <b>battleline</b>. "
        "They arrive <b>exhausted</b> (dimmed): they can't do anything until your next turn.",
        "Play your other two Untamed creatures. Each new creature goes on the left or right end of the line "
        "(a <b>flank</b>).",
    ], "Play Snufflegator and Dew Faerie.", [("play", "Snufflegator"), ("play", "Dew Faerie")]),
    Step([
        "That's all your Untamed cards. Your Sanctum and Shadows cards can't be played this turn.",
        "When you end your turn, your cards get ready again and you <b>draw up to 6 cards</b>. You have 3, so you'll "
        "draw 3.",
    ], "Click End turn.", [("end",)]),
    Step([
        "Your opponent chose Dis and played <b>Shaffles</b>. At the end of each of their turns, Shaffles makes you lose "
        "1 Æmber. You're down to 1. Let's get rid of it.",
        "You didn't forge a key at the start of this turn: that needs 6 Æmber, and you have 1.",
        "Your creatures are ready again, and they're all Untamed. You also drew Fuzzy Gruen, another Untamed creature.",
    ], "Choose Untamed.", [("house", "Untamed")]),
    Step([
        "Each turn, every ready creature of your house can be used once: to <b>reap</b>, to <b>fight</b>, or for an "
        "\"Action:\" ability printed on it. Then it's exhausted.",
        "<b>Fight:</b> your creature and an enemy creature each deal damage equal to their power to the other. "
        "A creature dealt as much damage as its power is destroyed. Snufflegator (4 power) beats Shaffles (2 power).",
        "Snufflegator also has <b>skirmish</b>: when it attacks, it takes no damage back.",
    ], "Click Snufflegator, then Fight, then click Shaffles.", [("fight", "Snufflegator"), ("card", "Shaffles")]),
    Step([
        "Shaffles is destroyed. <b>Reap:</b> a creature that reaps gains you 1 Æmber. Reaping is the main way to "
        "collect Æmber.",
        "Dew Faerie also says \"After Reap: Gain 1 Æmber\", so it gets you 2.",
    ], "Reap with Dust Pixie and with Dew Faerie.", [("reap", "Dust Pixie"), ("reap", "Dew Faerie")]),
    Step([
        "Fuzzy Gruen has an Æmber bonus of 2, but its text says your opponent gains 1. "
        "To read any card, right-click it (or tap a card that isn't glowing).",
    ], "Play Fuzzy Gruen.", [("play", "Fuzzy Gruen")]),
    Step([
        "You have 6 Æmber. If you still have 6 at the start of your next turn, you forge your first key.",
    ], "End your turn.", [("end",)]),
    Step([
        "<b>You forged your first key!</b> It happened by itself at the start of your turn and cost 6 Æmber. "
        "Two more to go.",
        "On their turn, Troll attacked Dew Faerie. Dew Faerie is <b>elusive</b>: the first time it's attacked each "
        "turn, no damage is dealt. Then they played Headhunter.",
        "Untamed again: four ready creatures, and you drew Fertility Chant.",
    ], "Choose Untamed.", [("house", "Untamed")]),
    Step([
        "Fighting Troll (8 power) or Headhunter (5 power) would destroy nothing and hurt your creatures. When a fight "
        "won't destroy anything, reaping is usually better.",
    ], "Reap with all four creatures.", [("reap", "Dust Pixie"), ("reap", "Snufflegator"), ("reap", "Dew Faerie"), ("reap", "Fuzzy Gruen")]),
    Step([
        "Fertility Chant is an <b>action</b> card: it does something once, then goes to your discard pile. "
        "It gives you 4 Æmber, and your opponent 2.",
    ], "Play Fertility Chant.", [("play", "Fertility Chant")]),
    Step([
        "9 Æmber: next turn you forge your second key.",
    ], "End your turn.", [("end",)]),
    Step([
        "<b>Second key forged!</b> One more and you win.",
        "Your opponent reaped with both creatures and played Punch: 3 damage to Dew Faerie. Elusive only stops "
        "attacks, so it was destroyed and went to your discard pile.",
        "<b>Watch out:</b> your opponent has <b>6 Æmber</b>. If they still have 6 at the start of their turn, they forge "
        "a key. Your Shadows cards can take Æmber from them.",
    ], "Choose Shadows.", [("house", "Shadows")]),
    Step([
        "<b>Stealing</b> moves Æmber from your opponent to you. Urchin steals 1 when you play it. That alone takes them "
        "down to 5, so they can't forge a key next turn.",
    ], "Play Urchin.", [("play", "Urchin")]),
    Step([
        "Magda the Rat steals 2 more. (If Magda ever leaves play, your opponent steals 2 back.)",
    ], "Play Magda the Rat.", [("play", "Magda the Rat")]),
    Step([
        "You have 6 Æmber and 2 keys. If you still have 6 when your turn comes back, you forge your third key and win.",
    ], "End your turn.", [("end",)]),
]
FLANK = Step(["Click a glowing space to put the creature on the left or right end of your line. "
              "In this game it makes no difference."], "Choose an end of your line.", [("flank", None)])
WAITING = "Your opponent's turn. Watch what they do."

_ACTIONS = {"play": PlayCard, "reap": Reap, "fight": Fight, "action": UseAction, "discard": DiscardCard}


def matches(move: Tuple, d, opt: Any) -> bool:
    kind = move[0]
    if kind == "keep":
        return d.kind == DecisionKind.MULLIGAN and opt is False
    if kind == "house":
        return d.kind == DecisionKind.CHOOSE_HOUSE and isinstance(opt, House) and opt.value == move[1]
    if kind == "end":
        return d.kind == DecisionKind.CHOOSE_ACTION and isinstance(opt, EndTurn)
    if kind in _ACTIONS:
        return d.kind == DecisionKind.CHOOSE_ACTION and type(opt) is _ACTIONS[kind] and opt.card.name == move[1]
    if kind == "flank":
        return d.kind == DecisionKind.CHOOSE_FLANK and (move[1] is None or opt == move[1])
    if kind == "card":
        return d.kind == DecisionKind.CHOOSE_CARDS and isinstance(opt, Card) and opt.name == move[1]
    raise ValueError(f"unknown move {move!r}")


class ScriptError(RuntimeError):
    """The game and the script disagree: a card or the engine changed under the tutorial."""


class GuidedGame(Game):
    """A game whose decks are stacked: after the shuffle, each deck's `TOP` cards are put on top, in order."""

    def _draw_opening_hand(self, pid: int, base_size: int) -> None:
        if not getattr(self, "_stacked", False):
            self._stacked = True
            for p, names in TOP.items():
                deck = self.players[p].deck
                rest = deck.cards()
                top = []
                for name in names:
                    card = next(c for c in rest if c.name == name)
                    rest.remove(card)
                    top.append(card)
                deck._cards = deque(top + rest)
        super()._draw_opening_hand(pid, base_size)


def new_game() -> Game:
    return GuidedGame(GameConfig(decks=(YOUR_DECK, BOT_DECK), seed=1, max_turns=40, first_player=BOT), execution="native")


class ScriptedBot:
    def __init__(self):
        self.i = 0

    def choose(self, game, pid: int):
        d = game.pending_decision
        if self.i >= len(BOT_SCRIPT):
            raise ScriptError(f"the bot's script ran out at {d.kind.name}")
        move = BOT_SCRIPT[self.i]
        hits = [o for o in d.options if matches(move, d, o)]
        if not hits:
            raise ScriptError(f"bot move {self.i} {move!r} doesn't fit {d.kind.name}: {d.options!r}")
        self.i += 1
        return [hits[0]] if d.kind == DecisionKind.CHOOSE_CARDS else hits[0]


class Guide:
    """Where the player is in `STEPS`, what they may pick now, and what the page should say."""

    def __init__(self):
        self.step = 0
        self.todo = list(STEPS[0].todo)

    @property
    def done(self) -> bool:
        return self.step >= len(STEPS)

    def _current(self, d) -> Tuple[Step, List[Tuple], str]:
        if d.kind == DecisionKind.CHOOSE_FLANK:
            return FLANK, list(FLANK.todo), "flank"
        if self.done:
            raise ScriptError(f"the guide ran out at {d.kind.name}")
        return STEPS[self.step], self.todo, str(self.step)

    def allowed(self, d) -> List[int]:
        _, todo, _ = self._current(d)
        out = [i for i, o in enumerate(d.options) if any(matches(m, d, o) for m in todo)]
        if not out:
            raise ScriptError(f"step {self.step} {todo!r} doesn't fit {d.kind.name}: {d.options!r}")
        return out

    def payload(self, d) -> dict:
        step, _, key = self._current(d)
        return {"key": key, "step": min(self.step + 1, len(STEPS)), "of": len(STEPS), "pages": list(step.say),
                "task": step.task, "allow": self.allowed(d)}

    def record(self, d, picks: List[int]) -> None:
        """After an allowed pick: tick off the move it made, and move on once the step is done."""
        if d.kind == DecisionKind.CHOOSE_FLANK:
            return
        opt = d.options[picks[0]]
        move = next(m for m in self.todo if matches(m, d, opt))
        self.todo.remove(move)
        if not self.todo:
            self.step += 1
            self.todo = list(STEPS[self.step].todo) if not self.done else []
