"""Fake players for testing a running site: sign up, queue, and play whole games with random legal choices.

    python -m webtools.fakeplayer --url http://127.0.0.1:8080 --players 3 [--games 1] [--think 0.2]

Also checks what the site sends: nothing hidden about the opponent may ever arrive.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import secrets
import time

import aiohttp


def check_hidden(msg, problems):
    b = msg.get("board")
    if not b:
        return
    opp = b["players"]["opp"]
    if opp["archive"] is not None:
        problems.append("opponent's archive was sent")
    seen = {c["iid"] for s in ("me", "opp") for z in ("hand", "archive", "discard", "purged", "creatures", "artifacts")
            for c in (b["players"][s][z] or [])} | {int(i) for i in b["upgrades"]}
    if len(seen) > 72:
        problems.append("more cards than exist")


def answer(d, rng):
    n = len(d["options"])
    if d["ordered"]:
        return rng.sample(range(n), n)
    if d["multi"]:
        return rng.sample(range(n), rng.randint(d["min"], min(d["max"], n)))
    # Mostly avoid ending the turn early, so games move along.
    good = [i for i, o in enumerate(d["options"]) if not o.get("end") and not o.get("confirm")] or list(range(n))
    return [rng.choice(good)]


async def player(url, games, think, level, tutorial=False, rng=None, out=None, stop_after=None):
    rng = rng or random.Random()
    out = out if out is not None else {}
    out.update(waits=[], results=[], problems=[], bots=[], bot_turns=[], updates=0)
    jar = aiohttp.CookieJar(unsafe=True)
    async with aiohttp.ClientSession(cookie_jar=jar) as s:
        async with s.post(url + "/api/register", json={"name": "t" + secrets.token_hex(5), "level": level}) as r:
            assert r.status == 200, await r.text()
        async with s.ws_connect(url + "/ws") as ws:
            asked, gid, waiting_since, t0 = time.time(), None, None, time.time()
            await ws.send_json({"type": "play", "tutorial": tutorial})
            async for raw in ws:
                m = json.loads(raw.data)
                if m["type"] == "notice":
                    out["problems"].append(m["text"])
                if m["type"] == "game":
                    out["updates"] += 1
                    check_hidden(m, out["problems"])
                    if m["id"] != gid:
                        gid = m["id"]
                        out["waits"].append(time.time() - asked)
                        out["bots"].append(m["bot"]["key"])
                    d = m["decision"]
                    if d:
                        if waiting_since:
                            out["bot_turns"].append(time.time() - waiting_since)
                            waiting_since = None
                        if think:
                            await asyncio.sleep(rng.expovariate(1 / think))
                        await ws.send_json({"type": "pick", "id": d["id"], "picks": answer(d, rng)})
                    elif m["thinking"] and waiting_since is None:
                        waiting_since = time.time()
                elif m["type"] == "over":
                    out["results"].append((m["bot"]["key"], m["score"], m["reason"], m["turns"], m["after"]["elo"], m["after"]["plus_minus"]))
                    if len(out["results"]) >= games:
                        break
                    asked = time.time()
                    await ws.send_json({"type": "play", "tutorial": tutorial})
                if stop_after and time.time() - t0 > stop_after:
                    break
    return out


async def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--players", type=int, default=1)
    ap.add_argument("--games", type=int, default=1)
    ap.add_argument("--think", type=float, default=0.0, help="average seconds a fake player takes per choice")
    ap.add_argument("--level", default="intermediate")
    ap.add_argument("--tutorial", action="store_true")
    args = ap.parse_args()
    outs = await asyncio.gather(*(player(args.url, args.games, args.think, args.level, args.tutorial, random.Random(i)) for i in range(args.players)))
    for o in outs:
        print(o["bots"], o["results"], "waits", [round(w, 1) for w in o["waits"]], "problems", o["problems"], "updates", o["updates"],
              "longest bot turn", round(max(o["bot_turns"] or [0]), 1))


if __name__ == "__main__":
    asyncio.run(main())
