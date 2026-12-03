"""What the browser is sent: one player's view of a game, as plain data.

Hidden cards are never sent, not even their ids (ids follow decklist order, so an id would give the card away).
The browser answers a decision with option numbers only; `decode` checks them.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from . import paths  # noqa: F401 -- import path
from gui.option_labels import describe_log_event, describe_option, describe_option_short, log_event_category, log_event_iid
from gui.snapshot import build_snapshot
from keyforge.actions import DiscardCard, EndTurn
from keyforge.cards.card import Card
from keyforge.cards.card_data import CARD_DEFS
from keyforge.enums import DecisionKind, House
from keyforge.replay import decode_choice

_MULTI = (DecisionKind.CHOOSE_CARDS, DecisionKind.ORDER_EFFECTS)
_PUBLIC = {"discard", "purged", "play_creature", "play_artifact", "upgrade"}
_FLAGS = ("exhausted", "stunned", "elusive", "skirmish", "taunt", "poison", "versatile")
_NUMBERS = ("power", "armor", "armor_used", "damage", "aember_captured", "hazardous", "assault", "power_counters",
            "aember_stored", "under_count")




def catalogue() -> Dict[str, dict]:
    """Every card's public text, sent once."""
    out = {}
    for name, c in CARD_DEFS.items():
        out[name] = {"house": c.house.value, "type": c.type.value, "text": c.text, "errata": c.errata, "art": art_name(name)}
    return out


_ART: Dict[str, str] = {}
_ART_PATHS: Dict[str, str] = {}


def art_name(name: str) -> str:
    if not _ART:
        for i, (n, c) in enumerate(sorted(CARD_DEFS.items())):
            _ART[n] = f"c{i:03d}"
            _ART_PATHS[_ART[n]] = c.image
    return _ART[name]


def art_path(art: str) -> Optional[str]:
    if not _ART:
        art_name(next(iter(CARD_DEFS)))
    return _ART_PATHS.get(art)


def _card(cs) -> dict:
    d = {"iid": cs.iid, "name": cs.name, "house": cs.house, "type": cs.type}
    if cs.zone in ("play_creature", "play_artifact", "upgrade"):
        d["flags"] = [f for f in _FLAGS if getattr(cs, f)] + (["shielded"] if cs.cannot_be_dealt_damage else [])
        d.update({k: getattr(cs, k) for k in _NUMBERS if getattr(cs, k)})
        if cs.upgrade_iids:
            d["upgrades"] = list(cs.upgrade_iids)
    return d


def _seen_hand(game, snap, pid: int, viewer: int) -> Optional[List[dict]]:
    if pid == viewer or viewer in game.players[pid].hand_revealed_to:
        return [_card(c) for c in snap.zone_cards(pid, "hand")]
    return None


def board(game, viewer: int) -> dict:
    snap = build_snapshot(game, viewer)
    players = {}
    upgrades = {c.iid: _card(c) for c in snap.cards.values() if c.zone == "upgrade"}
    for pid, p in snap.players.items():
        players["me" if pid == viewer else "opp"] = {
            "aember": p.aember, "keys": p.keys, "chains": p.chains, "house": p.selected_house, "key_cost": p.key_cost,
            "can_forge": p.can_forge, "deck": p.deck_count, "hand_count": p.hand_count, "archive_count": p.archive_count,
            "hand": _seen_hand(game, snap, pid, viewer),
            "archive": [_card(c) for c in snap.zone_cards(pid, "archive")] if pid == viewer else None,
            "discard": [_card(c) for c in snap.zone_cards(pid, "discard")],
            "purged": [_card(c) for c in snap.zone_cards(pid, "purged")],
            "creatures": [_card(c) for c in snap.zone_cards(pid, "play_creature")],
            "artifacts": [_card(c) for c in snap.zone_cards(pid, "play_artifact")],
        }
    return {"turn": snap.turn_number, "my_turn": snap.active_player == viewer, "players": players, "upgrades": upgrades,
            "first": snap.first_player == viewer, "over": snap.is_over}


def decks(game, viewer: int) -> dict:
    """Both decklists by house (decklists are open in KeyForge)."""
    out = {}
    for pid, p in game.players.items():
        by_house: Dict[str, List[str]] = {}
        for c in p.all_cards:
            by_house.setdefault(c.house.value, []).append(c.name)
        out["me" if pid == viewer else "opp"] = {h: sorted(v) for h, v in sorted(by_house.items())}
    return out


def _option_card(opt: Any) -> Optional[Card]:
    if isinstance(opt, Card):
        return opt
    c = getattr(opt, "card", None)
    return c if isinstance(c, Card) else None


def decision(game, viewer: int) -> Optional[dict]:
    d = game.pending_decision
    if game.is_over or d is None or d.player != viewer:
        return None
    view = game.view_for(viewer)
    me = view.me()
    multi = d.kind in _MULTI
    options = []
    for opt in d.options:
        card = _option_card(opt)
        o = {"label": describe_option(opt, d, view), "short": describe_option_short(opt) if not isinstance(opt, Card) else opt.name}
        if card is not None:
            o["iid"], o["name"] = card.instance_id, card.name
        if isinstance(opt, EndTurn):
            o["end"] = True
        if isinstance(opt, DiscardCard):
            o["confirm"] = True
        if isinstance(opt, House):
            o["house"] = opt.value
            if d.kind == DecisionKind.CHOOSE_HOUSE:
                in_hand = sum(1 for c in (me.hand or []) if c.house == opt)
                ready = sum(1 for c in me.creatures + me.artifacts if c.house == opt and not c.Exhausted)
                o["detail"] = f"{in_hand} in hand, {ready} ready in play"
        if d.kind == DecisionKind.MULLIGAN:
            o["label"] = f"New hand ({max(0, len(me.hand) - 1)} cards)" if opt is True else "Keep this hand"
        elif d.kind == DecisionKind.TAKE_ARCHIVE:
            o["label"] = "Take it into your hand" if opt is True else "Leave it there"
        options.append(o)
    out = {"id": len(game.choice_record), "kind": d.kind.name, "prompt": d.prompt, "options": options, "multi": multi,
           "ordered": d.kind == DecisionKind.ORDER_EFFECTS, "min": d.min_n, "max": d.max_n}
    if d.source_card is not None:
        out["source"] = d.source_card.name
    if d.kind == DecisionKind.CHOOSE_ACTION:
        blocked = {}
        usable = {o["iid"] for o in options if "iid" in o}
        player = game.players[viewer]
        for c in player.hand.cards():
            why = game.why_not_playable(viewer, c)
            if why:
                blocked[c.instance_id] = why
        for c in list(player.play_area.creatures) + list(player.play_area.artifacts):
            if c.instance_id not in usable:
                why = game.why_not_usable(viewer, c)
                if why:
                    blocked[c.instance_id] = why
        out["blocked"] = blocked
    return out


def decode(game, picks: Any) -> Any:
    """The browser's option numbers -> a legal choice, or ValueError."""
    d = game.pending_decision
    n = len(d.options)
    if not isinstance(picks, list) or len(picks) > n or not all(type(i) is int and 0 <= i < n for i in picks):
        raise ValueError("not a list of option numbers")
    if len(set(picks)) != len(picks):
        raise ValueError("an option was picked twice")
    if d.kind not in _MULTI:
        if len(picks) != 1:
            raise ValueError("pick exactly one option")
        return decode_choice(d, picks[0])
    if d.kind == DecisionKind.ORDER_EFFECTS:
        if len(picks) != n:
            raise ValueError("put every effect in order")
    elif not d.min_n <= len(picks) <= d.max_n:
        raise ValueError("wrong number of cards")
    return decode_choice(d, picks)


def log_lines(game, viewer: int, start: int) -> List[dict]:
    """The events from `start` on that `viewer` may see, as sentences."""
    out = []
    for ev in game.log.events[start:]:
        if viewer not in ev.visible_to:
            continue
        ev = ev.redacted_for(viewer)
        if ev.kind == "turn_start":
            mine = ev.data["player"] == viewer
            out.append({"t": f"Turn {ev.data['turn']}: {'your' if mine else 'opponent'}{'' if mine else chr(39) + 's'} turn", "c": "turn"})
            continue
        text = describe_log_event(ev, viewer)
        if text:
            out.append({"t": text[0].upper() + text[1:], "c": log_event_category(ev)})
    return out
