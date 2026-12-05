"""How strong is each self-declared level? A multilevel (hierarchical) model of the rated web games, for the paper.

    python -m webtools.levels [--db data/webplay.sqlite3] [--out data/levels.json]

Each player has their own Elo; each level (beginner, intermediate, advanced) has an average, and players within a
level are spread around it:

    Elo of player i  ~  Normal(mu[level of i], tau^2)        (one tau shared by the levels)

Game results enter exactly as in the site's rating (webplay/rating.py): win/loss only, against the bots' measured
Elos, with a rematch pair read together so its deck luck cancels. A player's strength is taken as fixed over their
games (no drift). Priors: flat on each mu over -1000..1000, flat on tau over 0..600.

The posterior is computed exactly on grids, no sampling: for each tau, the levels' mus are independent, so
p(tau | data) and p(mu | data) are sums over the grids.

Why not pool each level into one "player": the range of a pooled Elo shrinks with games alone, however different the
players are. Here the range of mu also reflects how many players there are and how much they differ (tau).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Sequence

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from webplay import paths  # noqa: E402
from webplay.rating import GRID, LEVELS, _W, _Z, _like, _p_win  # noqa: E402

MU = np.arange(-1000.0, 1001.0, 10.0)
TAU = np.arange(5.0, 601.0, 5.0)


def player_likelihood(results: Sequence[dict]) -> np.ndarray:
    """P(this player's rated results | Elo) on GRID, up to a constant. Pairs are read together, as in Rating.replay."""
    log = np.zeros(len(GRID))
    group: List[dict] = []

    def close():
        joint = np.ones((len(GRID), len(_Z)))
        for g in group:
            joint = joint * _like(_p_win(GRID, g["bot_elo"], -1.0 if g.get("swapped") else 1.0), g["score"])
        return np.log(np.maximum(joint @ _W, 1e-300))

    for g in results:
        if group and not (g.get("swapped") and g.get("pair") is not None and g["pair"] == group[0].get("pair")):
            log += close()
            group = []
        group.append(g)
        if g.get("pair") is None or g.get("swapped"):
            log += close()
            group = []
    if group:
        log += close()
    return np.exp(log - log.max())


def _normal_kernel(tau: float) -> np.ndarray:
    """(MU, GRID): density of a player's Elo given the level's mu and this tau."""
    k = np.exp(-0.5 * ((GRID[None, :] - MU[:, None]) / tau) ** 2)
    return k / k.sum(axis=1, keepdims=True)


def fit(players: Sequence[dict]) -> dict:
    """`players`: dicts with level and likelihood (on GRID). Returns the posterior summaries."""
    levels = [lv for lv in LEVELS if any(p["level"] == lv for p in players)]
    log_post_tau = np.zeros(len(TAU))
    mu_given_tau = {lv: np.zeros((len(TAU), len(MU))) for lv in levels}
    for t, tau in enumerate(TAU):
        k = _normal_kernel(tau)
        for lv in levels:
            logm = np.zeros(len(MU))
            for p in players:
                if p["level"] == lv:
                    logm += np.log(np.maximum(k @ p["likelihood"], 1e-300))  # P(results | mu, tau)
            top = logm.max()
            w = np.exp(logm - top)
            log_post_tau[t] += top + np.log(w.sum())
            mu_given_tau[lv][t] = w / w.sum()
    post_tau = np.exp(log_post_tau - log_post_tau.max())
    post_tau /= post_tau.sum()

    def summary(grid, p):
        cdf = np.cumsum(p)
        return {"mean": round(float((grid * p).sum())), "lo95": round(float(grid[np.searchsorted(cdf, 0.025)])),
                "hi95": round(float(grid[np.searchsorted(cdf, 0.975)]))}

    out = {"tau": summary(TAU, post_tau), "levels": {}, "players": []}
    post_mu = {lv: post_tau @ mu_given_tau[lv] for lv in levels}
    for lv in levels:
        members = [p for p in players if p["level"] == lv]
        out["levels"][lv] = {"players": len(members), "games": sum(p["games"] for p in members), **summary(MU, post_mu[lv])}
    for a, b in (("beginner", "intermediate"), ("intermediate", "advanced"), ("beginner", "advanced")):
        if a in post_mu and b in post_mu:  # P(mu_b > mu_a), the levels' mus being independent given tau
            pb = np.einsum("t,tm->tm", post_tau, mu_given_tau[b])
            pa_below = np.cumsum(mu_given_tau[a], axis=1) - mu_given_tau[a]  # P(mu_a < MU[j]) per tau
            out["levels"][f"P({b} > {a})"] = round(float((pb * pa_below).sum()), 3)
    # Each player's Elo, pulled toward their level's average (more so with few games).
    for p in players:
        post = np.zeros(len(GRID))
        for t, tau in enumerate(TAU):
            prior = mu_given_tau[p["level"]][t] @ _normal_kernel(tau)
            q = prior * p["likelihood"]
            post += post_tau[t] * q / q.sum()
        out["players"].append({"name": p["name"], "level": p["level"], "games": p["games"], **summary(GRID, post)})
    return out


def load_players(db_path: str) -> List[dict]:
    from webplay.store import Store

    store = Store(db_path)
    out = []
    for row in store.rated_players():
        results = store.rated_results(row["id"])
        out.append({"name": row["name"], "level": row["level"], "games": len(results), "likelihood": player_likelihood(results)})
    return out


def report(res: dict, bots: Dict[str, float]) -> str:
    lines = ["| Level | Players | Rated games | Average Elo | 95% range |", "|---|---|---|---|---|"]
    for lv in LEVELS:
        s = res["levels"].get(lv)
        if s:
            lines.append(f"| {lv} | {s['players']} | {s['games']} | {s['mean']} | {s['lo95']} to {s['hi95']} |")
    t = res["tau"]
    lines.append("")
    lines.append(f"Spread of players within a level (tau): {t['mean']} Elo (95%: {t['lo95']} to {t['hi95']}).")
    for k, v in res["levels"].items():
        if k.startswith("P("):
            lines.append(f"{k}: {v}")
    lines.append("")
    lines.append("Bots on the same scale: " + ", ".join(f"{k} {v:.0f}" for k, v in bots.items()))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", default=os.path.join(paths.DATA_DIR, "webplay.sqlite3"))
    ap.add_argument("--out", default=os.path.join(paths.DATA_DIR, "levels.json"))
    args = ap.parse_args()
    from webplay.roster import load_ratings

    players = load_players(args.db)
    if not players:
        print("No rated games yet.")
        return
    res = fit(players)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
        f.write("\n")
    print(report(res, load_ratings()))
    print(f"\nPer-player estimates in {args.out}")


if __name__ == "__main__":
    main()
