# KeyForge website

People play KeyForge against bots in their browser, hosted on this PC. Each game, both sides get a real Call of the
Archons deck (1,200 from Decks of KeyForge), the two within 2 SAS points of each other (`webplay/dealing.py`).

## Start it

```powershell
powershell -ExecutionPolicy Bypass -File start.ps1           # only this PC: http://localhost:8080
powershell -ExecutionPolicy Bypass -File start.ps1 -Lan      # your network too
powershell -ExecutionPolicy Bypass -File start.ps1 -Public   # anyone: https://jazzweller.github.io/keyforge/
```

**How `-Public` works.** Cloudflare's free tunnel (`cloudflared`) gives this PC a random link that changes every start.
`start.ps1` writes that link into the GitHub page repo (`Documents\keyforge-page`, a clone of
github.com/JazzWeller/keyforge) and pushes it. The page checks that the game answers (`/api/alive`), then sends the
player there. On Ctrl+C it marks the game offline. If the PC crashes instead, the page still says the game can't be
reached. GitHub takes about a minute to update the page after each start or stop.

**Restarting keeps players.** With `-Public` the server gets `--away-url` (the GitHub page). When it stops, every open
page is sent there (a `moved` message); if the server dies without saying so, an open page goes there after about 15
seconds without a connection. The GitHub page keeps checking every 10 seconds and forwards to the new link once it's
up, so a restart is Ctrl+C, then start again: nobody needs the new address. A game in progress still ends unrated.
An old Cloudflare link typed in by hand can't redirect (its tunnel is gone), so tell players to use the GitHub address.

Ctrl+C stops it. It needs Python 3.12 on Windows with `aiohttp`, `psutil` and `numpy`, and WSL's `~/torchenv` (as `play_best.ps1` does).

## What players see

1. **Sign up:** a name and a level (beginner, intermediate, advanced). Beginners start in the tutorial.
2. **Tutorial:** a guided game against a scripted bot, with set cards (`webplay/guided.py`). A guide on the table explains each step, and only the move it asks for can be clicked. The player wins on turn 10 by forging a third key; that marks the tutorial done. Then an unrated practice game with hints. The short rules stay under Help in every game (`static/tutorial.js`).
3. **Rated games:** in pairs. The site picks the opponent; the next rated game is a rematch against it with the two decks swapped. The player's Elo updates after each game.
4. **Leaderboard:** every rated player, next to the bots.
5. **Report bug:** a button in every game. It stops the game at once with no result (never rated; a rematch stays owed), saves the game as it stands (a replayable record, plus the board, choice, log and decks the player saw), and asks the player to describe the problem. Read them with `webtools/bugs.py`.

Returning players sign in with their name alone, from any device. Anyone who types a name can play as that player.

## Elo

- The bots' Elos are measured on the same real, SAS-matched decks players get (`bot_ratings.json`; the random-deck
  figures from before 2026-12-04 are kept in git-ignored `data/random-decks/`). HeuristicBot is 0, as in the report; weaker players and bots are below 0.
- A player's Elo is a probability curve. It starts wide (sd 300) around a guess for their level (beginner 0, intermediate 200, advanced 400), and each game sharpens it.
- **Next opponent:** the bot whose pair of games is expected to tell us the most (largest expected drop in the curve's entropy).
- **Only wins and losses count.** How lopsided a win was (keys) depends on play style, so it's recorded but never rated.
- **Rematches with the decks swapped.** Deck luck still decides a fair amount: fitted on 4,448 deck-swapped bot pairs, a
  deck pair's lean has a spread of 0.61 on the win/loss log-odds scale (`deck_model.json`, `webtools/fit_decks.py`; it was
  1.25 with random decks). The rating reads a
  pair together, so that luck cancels; a pair left at one game counts as one game. The rematch also flips who goes first.
- **Drift:** a player's strength may move about 5 Elo per game (was 15, which stopped the ± from ever getting below about
  140). Simulated against the real bots, the ± (95%) reached 100 after about 50 games (with the random-deck figures).
- Ratings are recomputed from the stored games, so nothing is lost if the method changes.
- Leaving ends your turn (the game plays on without you doing anything), and the bot plays its next turn. Only if it wins in
  that turn does the game count, as a loss; otherwise it isn't rated. The same goes for not moving for 5 minutes, or closing
  the page for 2 minutes. (Until 2026-12-06, leaving from turn 4 on was always a loss.)

## How many can play at once

Every second the site measures the PC's processor, graphics card and memory load. It also measures what each game costs,
per kind of bot. A new game starts only if the processor and graphics card, plus that game's expected cost, stay at or
under 60% (`-Target`), and memory stays at or under 60% (`RAM_LIMIT` in `webplay/load.py`). Memory is usually what runs
out first: the PC sits near 55% before anyone plays, which leaves room for about 9 games.
Everyone else waits in line, first come first served. So the limit moves with the bots in play and with whatever else the
PC is doing. A bot's cost starts at a cautious guess and moves to the measured average.

Five games may always run, however busy the PC is (`MIN_SEATS` in `webplay/load.py`): with fewer than five playing, the
next player starts at once even if other programs hold the PC above 60%. The 60% limits decide only the seats past five.

Games already running are never stopped, so other programs can still push the PC past 60%.

## Files

| File | What it does |
|---|---|
| `server.py` | accounts, queue, live games, pages |
| `webplay/game_proc.py` | one game in its own process |
| `webplay/boardview.py` | what a player may see; checks their choices |
| `webplay/guided.py` | the tutorial game: stacked decks, the bot's script, the guide's steps |
| `static/board.js` | the table: layout, card piles and animations, like the desktop game |
| `static/app.js` | the other pages, the connection, sending choices |
| `webplay/rating.py` | Elo estimate and choice of opponent |
| `webplay/load.py` | load, cost per game, room for more |
| `webplay/roster.py` | the bots |
| `webplay/dealing.py` | the decks: two real decks within 2 SAS points |
| `webplay/net_server.py` | the bots' network (runs in WSL) |
| `webplay/store.py` | the database, `data/webplay.sqlite3` (not in git) |
| `webtools/calibrate.py` | measures the bots' Elos |
| `webtools/margins.py` | deck-swapped bot games recording keys and Æmber (data/margins.jsonl) |
| `webtools/fit_decks.py` | fits deck luck from both bot logs, writes `deck_model.json` |
| `webtools/levels.py` | for the paper: each self-declared level's average Elo and the spread of players within it (multilevel model of the rated games) |
| `webtools/bugs.py` | bug reports: list them, show one in full (`ID`), save its whole state (`--json`), or add the game to the desktop app's Past Games to step through it (`--desktop`) |
| `webtools/players.py` | who signed up, how far each got in the tutorial (attempts recorded from 2026-12-05), games played |
| `webtools/fakeplayer.py` | fake players, for testing a running site |

Tests: `python -m unittest discover -s tests`
