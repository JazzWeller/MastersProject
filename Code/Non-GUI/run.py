#!/usr/bin/env python3
"""One entry point for everything that runs on the cluster (or anywhere).

    python run.py                 # list the methods and what each one asks for
    python run.py <method>        # run one

On a Slurm machine (`sbatch` on PATH) a method submits itself as a batch job
with that method's CPU / memory / GPU / time request; anywhere else it runs
right here with the same worker counts scaled to the machine. Inside a job
the same file runs the steps and forwards SIGTERM to the running step, which
saves and exits (exit 75, see ml/resume.py). A job never requeues itself: at
a time limit it saves and ends, and rerunning the method resumes it (every
training and evaluation step is resumable by run id, and saves as it goes).

Site settings (partition, account, modules, venv, data root, GPU type) live
in `cluster.json` next to this file (copy `cluster.example.json`), or in the
environment as KF_PARTITION, KF_CPU_PARTITION, KF_ACCOUNT, KF_QOS, KF_GRES (empty: --gpus=1), KF_GPU_CONSTRAINT, KF_EXCLUDE, KF_MODULES, KF_VENV,
KF_DATA, KF_MAX_TIME. Nothing else needs editing.

Keep METHODS current: a new tool or stage gets a row here, with its resources.
Standard library only.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
EXIT_PAUSED = 75  # ml/resume.py: state saved, same command resumes
ARCHS = ("none", "summary", "turn_tokens", "joint", "stream")  # network.history_arch (configs/tier0b_bc.json)

# --------------------------------------------------------------------- methods
# cpus / mem_gb / gpu / hours are the Slurm request. "{w}" in a step expands to
# the worker count: the allocated CPUs less `reserve` (the learner, the server
# and the main process), capped at `max_w`, and at one worker per `gb_per_w` GB.
# Steps run in order from this directory and stop at the first failure.
PY = "python"
# Tier 2's current runs: s0 (2026-10-19) trained at 85 samples per position and its value head memorized the
# buffer; s1 (sample_reuse 6, a capped backlog, held-out validation games) still memorized games (held-out value MSE
# ~1.1); s2 trains every position exactly once (`_ROUND3`), the learner the replays on s1's games chose (vs
# HeuristicBot: v1 0.968, v2 0.960). s3 (round 4) carries on from s2's best for 100k more games, with the gate over
# `gate_workers` processes (s2's gates took 1-4.4 h as one process beside the actors).
TIER2_RUN = "s3"
_ROUND3 = {"sample_reuse": 1, "policy_reuse": 1, "value_reuse": 1}
_ROUND4 = {**_ROUND3, "games": 100_000, "gate_workers": 6}
TIER2_INIT = {"v1": "tier2-v1-s2", "v2": "tier2-v2-s2"}  # the run each arm's TIER2_RUN warm-starts from (its best network)
DATA = "bc/tier0b"  # under $KEYFORGE_DATA


def _bc(arch):
    return dict(
        desc=f"Tier 0b behaviour cloning, history_arch={arch} (run hpc-{arch}); needs `data`",
        cpus=8, mem_gb=64, gpu=True, hours=48,
        steps=[[PY, "-m", "ml.bc_train_v2", "--config", "tier0b_bc.json", "--run", f"hpc-{arch}",
                "--data", f"{DATA}/packed_v2", "--override", json.dumps({"network": {"history_arch": arch}})]])


def _eval(arch):
    return dict(
        desc=f"search strength of hpc-{arch} vs HeuristicBot (100 sims, 100 paired seeds, within-turn)",
        cpus=32, mem_gb=64, gpu=True, hours=12, max_w=16,
        steps=[[PY, "-m", "tools.eval_v2", "--a", f"v2:hpc-{arch}", "--b", "heuristic", "--sims", "100",
                "--seeds", "100", "--workers", "{w}"]])


METHODS = {
    "setup": dict(
        desc="login node: create the venv, install numpy + torch, compile the engine (needs internet)",
        local=True, steps=[]),  # handled in setup()
    "check": dict(
        desc="15 min: python, torch, the GPU, bf16, compiled engine",
        cpus=4, mem_gb=16, gpu=True, hours=0.25, steps=[[PY, "run.py", "--check"]]),
    "test": dict(
        desc="the unit and interaction suites",
        cpus=8, mem_gb=32, gpu=True, hours=3, steps=[[PY, "-m", "unittest", "discover", "-s", "tests"]]),
    "data": dict(
        desc="Tier 0b corpus: games -> v2 shards -> packed (~150 GB scratch; resumable)",
        cpus=32, mem_gb=128, gpu=False, hours=12, max_w=32, gb_per_w=4,
        steps=[[PY, "-m", "sim.bc_corpus", "--config", "tier0b_bc.json", "--out", f"{DATA}/records", "--workers", "{w}"],
               [PY, "-m", "ml.dataset_v2", f"{DATA}/records", f"{DATA}/encoded_v2", "--workers", "{w}"],
               [PY, "-m", "ml.dataset_v2", f"{DATA}/encoded_v2", f"{DATA}/packed_v2", "--pack", "--workers", "{w}"]]),
    "tier0": dict(
        desc="Tier 0 (v1): data, screens 1-3, gate G1 (run `tier0`)",
        cpus=16, mem_gb=64, gpu=True, hours=24, max_w=16, gb_per_w=4,
        steps=[[PY, "-m", "tools.run_screens", "--run", "tier0", "--config", "tier0_bc.json",
                "--stages", "data,main,g1", "--workers", "{w}"]]),
    "screen5": dict(
        desc="Screen 5: generalization to held-out cards, v1 vs v2 (run screen5-v2)",
        cpus=32, mem_gb=128, gpu=True, hours=48, max_w=16, gb_per_w=4,
        steps=[[PY, "-m", "tools.screen5_v2", "--run", "screen5-v2", "--workers", "{w}"]]),
    "probe": dict(
        desc="linear probes and targeted-position probes on the trained hpc-* networks",
        cpus=8, mem_gb=64, gpu=True, hours=10,
        steps=[[PY, "-m", "tools.probe_v2", "--runs", ",".join(f"hpc-{a}" for a in ARCHS)],
               [PY, "-m", "tools.probe_targeted", "--data", f"{DATA}/packed_v2",
                "--runs", ",".join(f"hpc-{a}" for a in ARCHS)]]),
    "search-eval": dict(
        desc="gate G2: within-turn search + heuristic evaluator vs HeuristicBot",
        cpus=32, mem_gb=48, gpu=False, hours=12, max_w=32, gb_per_w=2,
        steps=[[PY, "-m", "tools.eval_search", "--agent", "search-within-turn", "--sims", "200", "--seeds", "100",
                "--gate", "0.55", "--workers", "{w}"]]),
    "diag": dict(
        desc="G3 diagnostics: hidden-information gap and the search-vs-simulations curve (heuristic evaluator)",
        cpus=32, mem_gb=48, gpu=False, hours=24, max_w=32, gb_per_w=2,
        steps=[[PY, "-m", "tools.diag_hidden_info", "--regime", "within_turn", "--sims", "100", "--workers", "{w}"],
               [PY, "-m", "tools.diag_search_curve", "--regime", "full_game", "--sims", "1", "10", "100", "1000",
                "--workers", "{w}"]]),
    "bench-engine": dict(
        desc="engine throughput (decisions/s, fork costs)",
        cpus=4, mem_gb=8, gpu=False, hours=1, steps=[[PY, "-m", "tools.bench_engine"]]),
    "bench-actors": dict(
        desc="actor-shaped search throughput on a trained net (not self-play); needs bc-none",
        cpus=16, mem_gb=48, gpu=True, hours=1, max_w=16,
        steps=[[PY, "-m", "tools.bench_actor_demand", "--v2-run", "hpc-none", "--workers", "{w}"]]),
    "status": dict(desc="login node: every run's derived numbers (tools.monitor)", local=True, steps=[[PY, "-m", "tools.monitor"]]),
    "pause": dict(desc="login node: ask this user's running jobs to save state and stop (rerun a method to resume)",
                  local=True, steps=[]),
    "export": dict(desc="login node: copy the Tier 2 runs' journals, gates, metrics, best/final networks and evals into "
                        "results/tier2 (then commit and push)", local=True,
                   steps=[[PY, "-m", "tools.export_results", f"tier2-v2-{TIER2_RUN}", f"tier2-v1-{TIER2_RUN}"]]),
    "ladder": dict(desc="login node: submit data, then bc-<arch> for every arch in parallel, then probe, with dependencies",
                   local=True, steps=[]),
}
for _a in ARCHS:
    METHODS[f"bc-{_a}"] = _bc(_a)
    METHODS[f"eval-{_a}"] = _eval(_a)
# Self-play: the smoke run only, so far (the observation plan's gate is open for it; Tier 2/3 come after it).
# "{port}" is a per-job port for the learner's inference server, so two jobs on one node never collide.
METHODS["smoke-selfplay"] = dict(
    desc="the training plan's self-play smoke run: server + actors + learner + gating, minutes (run smoke-sp)",
    cpus=8, mem_gb=32, gpu=True, hours=2,
    steps=[[PY, "-m", "ml.selfplay_train", "--run", "smoke-sp", "--config", "smoke_selfplay.json", "--port", "{port}"],
           [PY, "-m", "tools.monitor", "smoke-sp"]])
# Tier 2 (the training plan's M7, within-turn): O10's v2 network (A7) and its v1 twin (A0), each warm-started from its
# Tier 0b BC run (copied in as runs/tier0b2-a7 and runs/tier0b-a0, or trained here). Actors are CPU-bound: the node's
# cores less the learner, the server and (v2) the encoding pool. Workers are fixed when a run is created.
_TIER2 = {"v2": ("tier2_selfplay_v2.json", "tier0b2-a7", {"workers": 26, "encode_workers": 3, **_ROUND4}),
          "v1": ("tier2_selfplay_within_turn.json", "tier0b-a0", {"workers": 28, **_ROUND4})}
for _arm, (_cfg, _bc_run, _sp) in _TIER2.items():
    METHODS[f"tier2-{_arm}"] = dict(
        desc=f"Tier 2 self-play, network {_arm}, {_sp['games']:,} games from {TIER2_INIT[_arm]}'s best network "
             f"(run tier2-{_arm}-{TIER2_RUN}); resumable",
        cpus=32, mem_gb=128, gpu=True, hours=72,
        steps=[[PY, "-m", "ml.selfplay_train", "--run", f"tier2-{_arm}-{TIER2_RUN}", "--config", _cfg,
                "--init-run", TIER2_INIT[_arm],
                "--override", json.dumps({"selfplay": _sp}), "--port", "{port}"],
               [PY, "-m", "tools.monitor", f"tier2-{_arm}-{TIER2_RUN}"]])
METHODS["eval-tier2"] = dict(
    desc="Tier 2's result: each arm's best network vs HeuristicBot, then v2 vs v1 (100 sims, 100 paired seeds, as O10)",
    cpus=32, mem_gb=64, gpu=True, hours=24, max_w=16,
    steps=[[PY, "-m", "tools.eval_v2", "--a", f"{_arm}:tier2-{_arm}-{TIER2_RUN}", "--b", "heuristic", "--sims", "100",
            "--seeds", "100", "--workers", "{w}"] for _arm in ("v2", "v1")]
          + [[PY, "-m", "tools.eval_v2", "--a", f"v2:tier2-v2-{TIER2_RUN}", "--b", f"v1:tier2-v1-{TIER2_RUN}", "--sims", "100",
              "--seeds", "100", "--workers", "{w}"]])
# The rating ladder (after round 3 saturated HeuristicBot): every pair of these plays eval_v2's match (100 sims, 100
# paired seeds), one Bradley-Terry fit gives Elo with HeuristicBot at 0. Matches already played (here or by
# eval-tier2) are reused, and runs not there yet are skipped -- rerun it after each round to add the new networks.
LADDER = ["heuristic", "v1:tier0b-a0", "v2:tier0b2-a7", "v1:tier2-v1-s1", "v2:tier2-v2-s1", "v1:tier2-v1-s2",
          "v2:tier2-v2-s2", "v1:tier2-v1-s3", "v2:tier2-v2-s3"]
METHODS["eval-ladder"] = dict(
    desc="rating ladder: round robin of BC, round 2, 3 and 4 networks and HeuristicBot -> Elo (evals/ladder-tier2.json)",
    cpus=32, mem_gb=64, gpu=True, hours=24, max_w=16,
    steps=[[PY, "-m", "tools.ladder", "--name", "tier2", "--players", *LADDER, "--sims", "100", "--seeds", "100",
            "--workers", "{w}", "--skip-missing"]])
# Learner settings compared offline (after round 2's value memorization): each replays a finished Tier 2 run's games
# through a new learner from the same BC start -- in arrival order, at the pace its credit allows, no actors, no gates --
# and ends with its losses on every held-out position (journal "final_validation"). Same games, same held-out split.
# reuse6 is round 2's learner (the control); value1 trains each position's outcome once; once trains everything once.
REPLAY_SOURCE = "s1"
_REPLAY = {"reuse6": {}, "value1": {"value_reuse": 1}, "once": {"sample_reuse": 1, "policy_reuse": 1, "value_reuse": 1}}
for _arm, (_cfg, _bc_run, _sp) in _TIER2.items():
    for _var, _over in _REPLAY.items():
        METHODS[f"replay-{_arm}-{_var}"] = dict(
            desc=f"offline learner comparison: tier2-{_arm}-{REPLAY_SOURCE}'s games, learner '{_var}' "
                 f"(run replay-{_arm}-{_var}); resumable",
            cpus=32 if _arm == "v2" else 8, mem_gb=128, gpu=True, hours=24 if _arm == "v2" else 12,
            steps=[[PY, "-m", "ml.selfplay_train", "--run", f"replay-{_arm}-{_var}", "--config", _cfg, "--init-run", _bc_run,
                    "--replay-from", f"tier2-{_arm}-{REPLAY_SOURCE}",
                    "--override", json.dumps({"selfplay": dict(_over, **({"encode_workers": 28} if _arm == "v2" else {}))})]])
METHODS["eval-replay"] = dict(
    desc="each replay's final network vs HeuristicBot (100 sims, 100 paired seeds, as eval-tier2): the learners' strength",
    cpus=32, mem_gb=64, gpu=True, hours=12, max_w=16,
    steps=[[PY, "-m", "tools.eval_v2", "--a", f"{a}:replay-{a}-{v}@final", "--b", "heuristic", "--sims", "100",
            "--seeds", "100", "--workers", "{w}"] for a in _TIER2 for v in _REPLAY])
METHODS["export-replay"] = dict(
    desc="login node: copy the replay runs' journals, metrics and final networks into results/replay (then commit and push)",
    local=True, steps=[[PY, "-m", "tools.export_results", *[f"replay-{a}-{v}" for a in _TIER2 for v in _REPLAY],
                        "--out", os.path.join("results", "replay")]])
# ---- after Tier 2 round 4 -----------------------------------------------------------------------------------------
# The promotion rule for new runs: round 4's (0, 35) SPRT left 15 of v1's 20 gates undecided at 0.50-0.55, the learner
# gaining ~10-20 Elo per 1,000 steps. A (0, 15) SPRT stops clear cases early; at 400 games a candidate is promoted at
# one standard error over 0.5 (0.525). An equal candidate passes ~16% of the time -- cheap, as the learner's latest is
# almost never worse (the ladder) -- and the actors stop playing a network several promotions stale.
_GATE = {"gate_sprt": [0, 15], "gate_fallback_z": 1.0}
_LEARNER = {**_ROUND3, "gate_workers": 6, **_GATE}

# M9, the bake-off (AGENT_TRAINING_PLAN.md): the two search regimes, two seeds each, network v1 (level with v2 in
# strength at 2.4x the games/hour), every arm from the same BC network for 50k games with round 3's learner -- run
# tier2-v1-s2 is the same recipe (seed 0, the older gate). Full-game search costs what within-turn does per game
# (26 s each on one process, tier2-v1-s3 at 100 sims, 2026-10-28); the belief-oracle leaf 1.55x.
M9_ARMS = {"wt": "tier2_selfplay_within_turn.json", "fg": "tier3_selfplay_full_game.json"}
M9_SEEDS = (1, 2)
for _arm, _cfg in M9_ARMS.items():
    for _seed in M9_SEEDS:
        METHODS[f"m9-{_arm}-{_seed}"] = dict(
            desc=f"M9 bake-off: {'within-turn' if _arm == 'wt' else 'full-game'} self-play, seed {_seed}, 50k games "
                 f"from BC run tier0b-a0 (run m9-{_arm}-{_seed}); resumable",
            cpus=32, mem_gb=128, gpu=True, hours=72,
            steps=[[PY, "-m", "ml.selfplay_train", "--run", f"m9-{_arm}-{_seed}", "--config", _cfg, "--init-run", "tier0b-a0",
                    "--override", json.dumps({"seed": _seed, "selfplay": {"workers": 28, "games": 50_000, **_LEARNER}}),
                    "--port", "{port}"],
                   [PY, "-m", "tools.monitor", f"m9-{_arm}-{_seed}"]])
# The evaluation matrix: train regime x play regime x leaf estimator on seed 1 (8 cells), the matched cells of seed 2,
# and the anchors (HeuristicBot, the BC network with and without search). One ladder, Elo with HeuristicBot at 0.
_CELLS = [f"v1:m9-{t}-1#regime={r},leaf={leaf}" for t in M9_ARMS for r in ("within_turn", "full_game")
          for leaf in ("student", "belief_oracle")]
M9_LADDER = (["heuristic", "v1:tier0b-a0", "v1:tier0b-a0#search=none"] + _CELLS
             + ["v1:m9-wt-2#regime=within_turn,leaf=student", "v1:m9-fg-2#regime=full_game,leaf=student"])
METHODS["eval-m9"] = dict(
    desc="M9's evaluation matrix: 8 train x play x leaf cells, seed 2's matched cells, anchors -> Elo (ladder-m9.json)",
    cpus=32, mem_gb=64, gpu=True, hours=72, max_w=16,
    steps=[[PY, "-m", "tools.ladder", "--name", "m9", "--players", *M9_LADDER, "--sims", "100", "--seeds", "50",
            "--workers", "{w}", "--skip-missing"]])
# M9's two diagnostics on the strongest network so far: the search curve (one network at 10-300 simulations) and the
# hidden-information gap (the same network searching the true hidden state).
_BEST = "v1:tier2-v1-s3"
DIAG_LADDER = ["heuristic", f"{_BEST}#search=none", f"{_BEST}#sims=10", f"{_BEST}#sims=30", _BEST, f"{_BEST}#sims=300",
               f"{_BEST}#sims=1000", f"{_BEST}#resample=exact"]  # no search and 1,000 sims added 2026-11-17 (table 2)
METHODS["diag-m9"] = dict(
    desc="M9 diagnostics on tier2-v1-s3: the search curve (10/30/100/300 sims) and the hidden-information gap (ladder-diag.json)",
    cpus=32, mem_gb=64, gpu=True, hours=48, max_w=16,
    steps=[[PY, "-m", "tools.ladder", "--name", "diag", "--players", *DIAG_LADDER, "--sims", "100", "--seeds", "100",
            "--workers", "{w}", "--skip-missing"]])

# M11, the curriculum's next stage: random legal decks over all 370 cards, each arm warm-started from its round 4 best.
# Evaluated on 32 deck pairs never used in training (deck seed 2), where v2's card meaning should earn its cost.
for _arm, (_cfg, _bc_run, _sp) in _TIER2.items():
    METHODS[f"m11-{_arm}"] = dict(
        desc=f"M11: {_arm} self-play on random legal decks, 50k games from tier2-{_arm}-s3's best (run m11-{_arm}); resumable",
        cpus=32, mem_gb=128, gpu=True, hours=72,
        steps=[[PY, "-m", "ml.selfplay_train", "--run", f"m11-{_arm}", "--config", _cfg, "--init-run", f"tier2-{_arm}-s3",
                "--override", json.dumps({"pool": {"deck_source": "random"},
                                          "selfplay": {**{k: v for k, v in _sp.items() if k in ("workers", "encode_workers")},
                                                       "games": 50_000, **_LEARNER}}),
                "--port", "{port}"],
               [PY, "-m", "tools.monitor", f"m11-{_arm}"]])
M11_LADDER = ["heuristic", "v1:tier0b-a0", "v2:tier0b2-a7", "v1:tier2-v1-s3", "v2:tier2-v2-s3", "v1:m11-v1", "v2:m11-v2",
              "v1:real-v1", "v2:real-v2"]  # the real-deck agents added 2026-11-17 (table 1)
METHODS["eval-m11"] = dict(
    desc="M11: BC, round 4 and random-deck networks on 32 held-out random deck pairs -> Elo (ladder-m11.json)",
    cpus=32, mem_gb=64, gpu=True, hours=48, max_w=16,
    steps=[[PY, "-m", "tools.ladder", "--name", "m11", "--players", *M11_LADDER, "--sims", "100", "--seeds", "64",
            "--deck-set", "32", "--workers", "{w}", "--skip-missing"]])
# The fixed yardstick: Fignor and Igor, so a network that generalizes shows if it gets worse there. Every network that
# matters goes on this list. 100 seeds, like eval-ladder, whose finished matches among these players it reuses.
BASELINE_LADDER = ["heuristic", "v1:tier0b-a0", "v2:tier0b2-a7", "v1:tier2-v1-s3", "v2:tier2-v2-s3",
                   "v1:m9-wt-1", "v1:m9-wt-2", "v1:m9-fg-1", "v1:m9-fg-2", "v1:m11-v1", "v2:m11-v2",
                   "v1:real-v1", "v2:real-v2",
                   "v1:real-v1-s1", "v1:real-v1-s2", "v1:dmc-1#mode=q", "v1:dmc-long#mode=q",  # the paper's runs, 2026-11-20
                   "v1:dmc-matched#mode=q"]
_BASELINE_STEP = [PY, "-m", "tools.ladder", "--name", "baseline", "--players", *BASELINE_LADDER, "--sims", "100", "--seeds", "100",
                  "--workers", "{w}", "--skip-missing"]
METHODS["eval-baseline"] = dict(
    desc="every network that matters on Fignor and Igor, the fixed yardstick -> Elo (ladder-baseline.json)",
    cpus=32, mem_gb=64, gpu=True, hours=48, max_w=16,
    steps=[_BASELINE_STEP])
# Real decks only from here on (keyforge/cards/data/decklists/phase3.json, Decks of KeyForge exports across the whole
# SAS range, mavericks included): each arm warm-started from its random-deck best, training on the train split.
for _arm, (_cfg, _bc_run, _sp) in _TIER2.items():
    METHODS[f"real-{_arm}"] = dict(
        desc=f"{_arm} self-play on the real Phase 3 decks' train split, 50k games from m11-{_arm}'s best (run real-{_arm}); resumable",
        cpus=32, mem_gb=128, gpu=True, hours=72,
        steps=[[PY, "-m", "ml.selfplay_train", "--run", f"real-{_arm}", "--config", _cfg, "--init-run", f"m11-{_arm}",
                "--override", json.dumps({"pool": {"deck_source": "list", "deck_list": "phase3", "split": "train"},
                                          "selfplay": {**{k: v for k, v in _sp.items() if k in ("workers", "encode_workers")},
                                                       "games": 50_000, **_LEARNER}}),
                "--port", "{port}"],
               [PY, "-m", "tools.monitor", f"real-{_arm}"]])
REAL_TEST_LADDER = ["heuristic", "v1:tier0b-a0", "v2:tier0b2-a7", "v1:tier2-v1-s3", "v2:tier2-v2-s3", "v1:m11-v1", "v2:m11-v2",
                    "v1:real-v1", "v2:real-v2"]
REAL_TRAIN_LADDER = list(REAL_TEST_LADDER)  # every network, as on the test split (2026-11-17, table 1)
METHODS["eval-real"] = dict(
    desc="real decks: every network on the held-out split, the gap to the train split, then Fignor and Igor (ladder-real-test, -train, -baseline)",
    cpus=32, mem_gb=64, gpu=True, hours=48, max_w=16,
    steps=[[PY, "-m", "tools.ladder", "--name", "real-test", "--players", *REAL_TEST_LADDER, "--sims", "100", "--seeds", "100",
            "--deck-list", "phase3", "--deck-split", "test", "--workers", "{w}", "--skip-missing"],
           [PY, "-m", "tools.ladder", "--name", "real-train", "--players", *REAL_TRAIN_LADDER, "--sims", "100", "--seeds", "100",
            "--deck-list", "phase3", "--deck-split", "train", "--workers", "{w}", "--skip-missing"],
           _BASELINE_STEP])
METHODS["export-real"] = dict(
    desc="login node: copy the real-deck runs, ladders and evals into results/real (then commit and push)", local=True,
    steps=[[PY, "-m", "tools.export_results", "real-v1", "real-v2", "--out", os.path.join("results", "real")]])
# Does size help? Two networks, one corpus, one set of games: BC on the real decks' train split, then each learns from
# real-v1's 50k self-play games (no actors, no gates). Only the size differs, so the ladder answers it in a day or so
# rather than a fresh 300k-game lineage. size-256 then continues in self-play as big-v1.
SIZE_DATA = "bc/size"  # under $KEYFORGE_DATA
SIZES = {128: 4, 256: 8}
METHODS["size-data"] = dict(
    desc="real-deck BC corpus for the size test: 60k games -> v1 shards (bc/size; resumable)",
    cpus=32, mem_gb=128, gpu=False, hours=12, max_w=32, gb_per_w=4,
    steps=[[PY, "-m", "sim.bc_corpus", "--config", "size_bc_v1.json", "--out", f"{SIZE_DATA}/records", "--workers", "{w}"],
           [PY, "-m", "ml.dataset", f"{SIZE_DATA}/records", f"{SIZE_DATA}/encoded", "--workers", "{w}"]])
for _d, _layers in SIZES.items():
    METHODS[f"size-bc-{_d}"] = dict(
        desc=f"size test: behaviour cloning at {_d}/{_layers} on the real-deck corpus (run size-bc-{_d}); needs size-data; resumable",
        cpus=8, mem_gb=64, gpu=True, hours=24,
        steps=[[PY, "-m", "ml.bc_train", "--config", "size_bc_v1.json", "--run", f"size-bc-{_d}", "--data", f"{SIZE_DATA}/encoded",
                "--override", json.dumps({"network": {"d_model": _d, "layers": _layers, "ff": 4 * _d}})]])
    METHODS[f"size-{_d}"] = dict(
        desc=f"size test: {_d}/{_layers} from its BC network learns from real-v1's games (run size-{_d}); resumable",
        cpus=8, mem_gb=128, gpu=True, hours=24,
        steps=[[PY, "-m", "ml.selfplay_train", "--run", f"size-{_d}", "--config", "tier2_selfplay_within_turn.json",
                "--init-run", f"size-bc-{_d}", "--replay-from", "real-v1", "--override", json.dumps({"selfplay": _ROUND3})]])
SIZE_LADDER = ["heuristic", "v1:m11-v1", "v1:real-v1", "v1:size-bc-128", "v1:size-bc-256", "v1:size-128@final", "v1:size-256@final"]
METHODS["eval-size"] = dict(
    desc="size test: both sizes, BC and after real-v1's games, on the held-out real decks -> Elo (ladder-size.json)",
    cpus=32, mem_gb=64, gpu=True, hours=24, max_w=16,
    steps=[[PY, "-m", "tools.ladder", "--name", "size", "--players", *SIZE_LADDER, "--sims", "100", "--seeds", "100",
            "--deck-list", "phase3", "--deck-split", "test", "--workers", "{w}", "--skip-missing"]])
METHODS["export-size"] = dict(
    desc="login node: copy the size-test runs, ladders and evals into results/size (then commit and push)", local=True,
    steps=[[PY, "-m", "tools.export_results", *[f"size-bc-{d}" for d in SIZES], *[f"size-{d}" for d in SIZES],
            "--out", os.path.join("results", "size")]])
METHODS["big-v1"] = dict(
    desc="256/8 self-play on the real decks' train split, 50k games from size-256's final network (run big-v1); resumable",
    cpus=32, mem_gb=128, gpu=True, hours=72,
    steps=[[PY, "-m", "ml.selfplay_train", "--run", "big-v1", "--config", "tier2_selfplay_within_turn.json", "--init-run", "size-256@final",
            "--override", json.dumps({"pool": {"deck_source": "list", "deck_list": "phase3", "split": "train"},
                                      "selfplay": {"workers": 28, "games": 50_000, **_LEARNER}}),
            "--port", "{port}"],
           [PY, "-m", "tools.monitor", "big-v1"]])
# Round 1 of the last three (2026-11-12). A: where the final agent's strength comes from, on the held-out real decks
# -- real-v1 at 10/30/100/300 simulations, its network alone, and searching the true hidden state. B: why training
# stopped improving -- three continuations of real-v1, 20k games each on the train split: the control, three times
# the search per move in self-play (both playout caps), and no gate (the actors always play the newest network).
# Every arm is rated at 100 simulations, so a difference is the training, not the play.
_R1 = "v1:real-v1"
ANATOMY_LADDER = ["heuristic", f"{_R1}#search=none", f"{_R1}#sims=10", f"{_R1}#sims=30", _R1, f"{_R1}#sims=300",
                  f"{_R1}#resample=exact"]
METHODS["eval-anatomy"] = dict(
    desc="real-v1 on the held-out real decks: 10-300 simulations, no search, true hidden state -> Elo (ladder-anatomy.json)",
    cpus=32, mem_gb=64, gpu=True, hours=48, max_w=16,
    steps=[[PY, "-m", "tools.ladder", "--name", "anatomy", "--players", *ANATOMY_LADDER, "--sims", "100", "--seeds", "100",
            "--deck-list", "phase3", "--deck-split", "test", "--workers", "{w}", "--skip-missing"]])
# Does the search curve keep rising? real-v1 at 1,000 simulations joins the anatomy ladder: the 21 matches already
# played are reused by filename, so only its 7 matches are new (each about 10x a 100-sim game on the 1,000 side).
METHODS["eval-anatomy-1000"] = dict(
    desc="real-v1 at 1,000 simulations added to the anatomy ladder (7 new matches on the held-out real decks) -> ladder-anatomy.json",
    cpus=32, mem_gb=64, gpu=True, hours=48, max_w=16,
    steps=[[PY, "-m", "tools.ladder", "--name", "anatomy", "--players", *ANATOMY_LADDER, f"{_R1}#sims=1000", "--sims", "100",
            "--seeds", "100", "--deck-list", "phase3", "--deck-split", "test", "--workers", "{w}", "--skip-missing"]])
METHODS["export-anatomy"] = dict(
    desc="login node: copy the anatomy ladder and the 1,000-simulation matches into results/anatomy (then commit and push)",
    local=True,
    steps=[[PY, "-m", "tools.export_results", "--match", "ladder-anatomy", "--match", "sims=1000", "--out",
            os.path.join("results", "anatomy")]])
PLATEAU_ARMS = {"ctrl": {}, "sims300": {"playout_cap_full": 300, "playout_cap_small": 75}, "nogate": {"gate_mode": "always"}}
for _arm, _over in PLATEAU_ARMS.items():
    METHODS[f"plateau-{_arm}"] = dict(
        desc=f"why training plateaued, arm '{_arm}': 20k games on the real train split from real-v1's best (run plateau-{_arm}); resumable",
        cpus=32, mem_gb=128, gpu=True, hours=72,
        steps=[[PY, "-m", "ml.selfplay_train", "--run", f"plateau-{_arm}", "--config", "tier2_selfplay_within_turn.json",
                "--init-run", "real-v1",
                "--override", json.dumps({"pool": {"deck_source": "list", "deck_list": "phase3", "split": "train"},
                                          "selfplay": {"workers": 28, "games": 20_000, **_LEARNER, **_over}}),
                "--port", "{port}"],
               [PY, "-m", "tools.monitor", f"plateau-{_arm}"]])
# Each arm's last network (@final): a gated arm's best is the warm start until a gate passes, which would rate real-v1 again.
PLATEAU_LADDER = ["heuristic", _R1, *[f"v1:plateau-{a}@final" for a in PLATEAU_ARMS]]
METHODS["eval-plateau"] = dict(
    desc="the three plateau arms and real-v1 on the held-out real decks, then on Fignor and Igor (ladder-plateau, -plateau-fi)",
    cpus=32, mem_gb=64, gpu=True, hours=48, max_w=16,
    steps=[[PY, "-m", "tools.ladder", "--name", "plateau", "--players", "v1:m11-v1", *PLATEAU_LADDER, "--sims", "100",
            "--seeds", "100", "--deck-list", "phase3", "--deck-split", "test", "--workers", "{w}", "--skip-missing"],
           [PY, "-m", "tools.ladder", "--name", "plateau-fi", "--players", "v1:tier2-v1-s3", *PLATEAU_LADDER, "--sims", "100",
            "--seeds", "100", "--workers", "{w}", "--skip-missing"]])
METHODS["export-plateau"] = dict(
    desc="login node: copy the plateau runs, ladders and evals into results/plateau (then commit and push)", local=True,
    steps=[[PY, "-m", "tools.export_results", *[f"plateau-{a}" for a in PLATEAU_ARMS], "--out", os.path.join("results", "plateau")]])
# The plateau arms again, each with its outcome targets weighted by how surprising the result was given the decks'
# SAS (ml/sas_weight.py; Elo per SAS point fitted on real-v1's own games), so a weak deck's expected loss moves the
# value head less and an upset more. Compared with the unweighted arms by eval-plateau-sasw.
SASW = {"sas_weighting": {"deck_list": "phase3", "elo_per_sas": "fit:real-v1"}}
for _arm, _over in PLATEAU_ARMS.items():
    METHODS[f"plateau-sasw-{_arm}"] = dict(
        desc=f"plateau arm '{_arm}' with SAS-surprise-weighted outcome targets: 20k games from real-v1 (run plateau-sasw-{_arm}); resumable",
        cpus=32, mem_gb=128, gpu=True, hours=72,
        steps=[[PY, "-m", "ml.selfplay_train", "--run", f"plateau-sasw-{_arm}", "--config", "tier2_selfplay_within_turn.json",
                "--init-run", "real-v1",
                "--override", json.dumps({"pool": {"deck_source": "list", "deck_list": "phase3", "split": "train"},
                                          "selfplay": {"workers": 28, "games": 20_000, **_LEARNER, **_over, **SASW}}),
                "--port", "{port}"],
               [PY, "-m", "tools.monitor", f"plateau-sasw-{_arm}"]])
PLATEAU_SASW_LADDER = ["heuristic", _R1, *[f"v1:plateau-{a}@final" for a in PLATEAU_ARMS],
                       *[f"v1:plateau-sasw-{a}@final" for a in PLATEAU_ARMS]]
METHODS["eval-plateau-sasw"] = dict(
    desc="the weighted and unweighted plateau arms and real-v1, held-out real decks then Fignor and Igor (ladder-plateau-sasw, -fi)",
    cpus=32, mem_gb=64, gpu=True, hours=72, max_w=16,
    steps=[[PY, "-m", "tools.ladder", "--name", "plateau-sasw", "--players", "v1:m11-v1", *PLATEAU_SASW_LADDER, "--sims", "100",
            "--seeds", "100", "--deck-list", "phase3", "--deck-split", "test", "--workers", "{w}", "--skip-missing"],
           [PY, "-m", "tools.ladder", "--name", "plateau-sasw-fi", "--players", "v1:tier2-v1-s3", *PLATEAU_SASW_LADDER,
            "--sims", "100", "--seeds", "100", "--workers", "{w}", "--skip-missing"]])
METHODS["export-plateau-sasw"] = dict(
    desc="login node: copy the weighted plateau runs, ladders and evals into results/plateau-sasw (then commit and push)",
    local=True,
    steps=[[PY, "-m", "tools.export_results", *[f"plateau-sasw-{a}" for a in PLATEAU_ARMS], "--out",
            os.path.join("results", "plateau-sasw")]])
# ---- the report's four tables (2026-11-17): the runs that fill their empty cells ----------------------------------
# Table 1 (strength by deck set): the real-deck agents on the random held-out decks, every network on the real train
# split. Both ladders keep their names and gain the missing players, so every match already played is reused.
_M11_STEP = [PY, "-m", "tools.ladder", "--name", "m11", "--players", *M11_LADDER, "--sims", "100", "--seeds", "64",
             "--deck-set", "32", "--workers", "{w}", "--skip-missing"]
_REAL_TRAIN_STEP = [PY, "-m", "tools.ladder", "--name", "real-train", "--players", *REAL_TRAIN_LADDER, "--sims", "100",
                    "--seeds", "100", "--deck-list", "phase3", "--deck-split", "train", "--workers", "{w}", "--skip-missing"]
METHODS["eval-table1"] = dict(
    desc="table 1: real-v1/v2 join the random-deck ladder (m11), every network joins the real train-split ladder (real-train)",
    cpus=32, mem_gb=64, gpu=True, hours=48, max_w=16, steps=[_M11_STEP, _REAL_TRAIN_STEP])
# Table 2 (search at play time): the specialist's curve gains no search and 1,000 sims (diag); the imitation network
# gets the whole curve on Fignor and Igor (anatomy-bc). Two jobs: each holds seven 1,000-sim matches (~1.6 h apiece).
METHODS["eval-diag"] = dict(
    desc="table 2: tier2-v1-s3 on Fignor and Igor, no search to 1,000 sims and the true hidden state (ladder-diag.json)",
    cpus=32, mem_gb=64, gpu=True, hours=48, max_w=16,
    steps=[[PY, "-m", "tools.ladder", "--name", "diag", "--players", *DIAG_LADDER, "--sims", "100", "--seeds", "100",
            "--workers", "{w}", "--skip-missing"]])
_BC = "v1:tier0b-a0"
ANATOMY_BC_LADDER = ["heuristic", f"{_BC}#search=none", f"{_BC}#sims=10", f"{_BC}#sims=30", _BC, f"{_BC}#sims=300",
                     f"{_BC}#sims=1000", f"{_BC}#resample=exact"]
METHODS["eval-anatomy-bc"] = dict(
    desc="table 2: the imitation network (tier0b-a0) on Fignor and Igor, no search to 1,000 sims and the true hidden state (ladder-anatomy-bc.json)",
    cpus=32, mem_gb=64, gpu=True, hours=48, max_w=16,
    steps=[[PY, "-m", "tools.ladder", "--name", "anatomy-bc", "--players", *ANATOMY_BC_LADDER, "--sims", "100",
            "--seeds", "100", "--workers", "{w}", "--skip-missing"]])
# Table 3 (design and training choices), the real-deck column and the size row's fixed-deck cell: real-v1 searching
# full-game and with the belief-oracle leaf on the held-out real decks (design-real); the size test's two networks on
# Fignor and Igor (size-fi); M9's four networks (within-turn vs full-game self-play search) on the real decks (m9-real).
DESIGN_REAL_LADDER = ["heuristic", _R1, f"{_R1}#regime=full_game", f"{_R1}#leaf=belief_oracle"]
SIZE_FI_LADDER = ["heuristic", _R1, "v1:size-128@final", "v1:size-256@final"]
M9_REAL_LADDER = ["heuristic", *[f"v1:m9-{a}-{k}" for a in M9_ARMS for k in M9_SEEDS]]
METHODS["eval-table3"] = dict(
    desc="table 3: real-v1 with full-game search and the oracle leaf on real decks (design-real), the size networks on Fignor and Igor (size-fi), M9's networks on real decks (m9-real)",
    cpus=32, mem_gb=64, gpu=True, hours=24, max_w=16,
    steps=[[PY, "-m", "tools.ladder", "--name", "design-real", "--players", *DESIGN_REAL_LADDER, "--sims", "100",
            "--seeds", "100", "--deck-list", "phase3", "--deck-split", "test", "--workers", "{w}", "--skip-missing"],
           [PY, "-m", "tools.ladder", "--name", "size-fi", "--players", *SIZE_FI_LADDER, "--sims", "100", "--seeds", "100",
            "--workers", "{w}", "--skip-missing"],
           [PY, "-m", "tools.ladder", "--name", "m9-real", "--players", *M9_REAL_LADDER, "--sims", "100", "--seeds", "100",
            "--deck-list", "phase3", "--deck-split", "test", "--workers", "{w}", "--skip-missing"]])
METHODS["export-tables"] = dict(
    desc="login node: every ladder into results/tables, then the four report tables (then commit and push)",
    local=True,
    steps=[[PY, "-m", "tools.export_results", "--match", "ladder-", "--out", os.path.join("results", "tables")],
           [PY, "-m", "tools.report_tables", "--results", "results", "--out", os.path.join("results", "tables")]])


# What a SAS advantage is worth (2026-11-13): real-v1 on pairs of held-out real decks grouped by SAS gap, against
# itself (the deck's advantage alone) and against HeuristicBot (its skill against a deck deficit), single games and
# Adaptive matches (own decks, swapped decks, then a chain bid for the deck that won both). One deck pair per seed.
SAS_GAPS = ["0-5", "5-10", "10-20", "20-60"]
SAS_PAIRS = [(_R1, _R1), (_R1, "heuristic")]


def _sas_steps(fmt):
    return [[PY, "-m", "tools.eval_v2", "--a", a, "--b", b, "--sims", "100", "--seeds", "100", "--unit", "1",
             "--deck-list", "phase3", "--deck-split", "test", "--sas-gap", gap, "--format", fmt, "--workers", "{w}"]
            for a, b in SAS_PAIRS for gap in SAS_GAPS]


METHODS["eval-sas"] = dict(
    desc="real-v1 vs itself and vs HeuristicBot on held-out real deck pairs by SAS gap (0-5/5-10/10-20/20-60), single games",
    cpus=32, mem_gb=64, gpu=True, hours=24, max_w=16, steps=_sas_steps("archon"))
METHODS["eval-sas-adaptive"] = dict(
    desc="the same pairs as eval-sas, as Adaptive matches (best of three, chain bid for the deck that won both)",
    cpus=32, mem_gb=64, gpu=True, hours=48, max_w=16, steps=_sas_steps("adaptive"))
METHODS["export-sas"] = dict(
    desc="login node: copy eval-sas(-adaptive)'s evals into results/sas and write results/sas/sas_report.json (then commit and push)",
    local=True,
    steps=[[PY, "-m", "tools.export_results", "--match", "_gap", "--out", os.path.join("results", "sas")],
           [PY, "-m", "tools.sas_report", os.path.join("results", "sas", "evals"), "--out",
            os.path.join("results", "sas", "sas_report.json")]])
METHODS["export-m9"] = dict(
    desc="login node: copy the M9 runs, ladders and evals into results/m9 (then commit and push)", local=True,
    steps=[[PY, "-m", "tools.export_results", *[f"m9-{a}-{s}" for a in M9_ARMS for s in M9_SEEDS],
            "--out", os.path.join("results", "m9")]])
METHODS["export-m11"] = dict(
    desc="login node: copy the M11 runs, ladders and evals into results/m11 (then commit and push)", local=True,
    steps=[[PY, "-m", "tools.export_results", "m11-v1", "m11-v2", "--out", os.path.join("results", "m11")]])
# ---- for the paper (2026-11-20): baselines from outside the lineage, seed replicates, training curves -------------
# Search-free Deep Monte-Carlo (the training plan's M8, DouZero's method): the same v1 network and BC start as M9
# (tier0b-a0, Fignor and Igor), its Q head trained on Monte-Carlo returns, epsilon-greedy actors, no search anywhere.
# dmc-1 plays M9's 50k games; dmc-long 500k, since a search-free game costs a small fraction of a searched one.
DMC_RUNS = {"dmc-1": 50_000, "dmc-long": 500_000}
for _run, _games in DMC_RUNS.items():
    METHODS[_run] = dict(
        desc=f"M8 search-free Deep Monte-Carlo on Fignor and Igor, {_games:,} games from BC run tier0b-a0 (run {_run}); resumable",
        cpus=32, mem_gb=128, gpu=True, hours=72,
        steps=[[PY, "-m", "ml.selfplay_train", "--run", _run, "--config", "tier4_dmc.json", "--mode", "dmc",
                "--init-run", "tier0b-a0",
                "--override", json.dumps({"seed": 1, "selfplay": {"workers": 28, "games": _games, **_LEARNER}}),
                "--port", "{port}"],
               [PY, "-m", "tools.monitor", _run]])
# dmc-1 and dmc-long ended on their game budgets after 1.3k and 2.2k gradient steps (0.1 and 0.9 learner hours): their
# actors outran the learner 2.4:1 and most games were never trained on, so they are not a fair baseline. dmc-matched
# gets the updates real-v1 had (13,127 steps of 1,024 positions; `selfplay.max_steps`, the LR schedule spans them) and
# plays as many games as that takes -- the game budget is only a ceiling. 2 actor workers, not 28: at 28 the actors
# ran 35:1 ahead of the learner and wrote ~0.43 MB of shards a game (303 GB by step 2,058, 2026-11-28; the home
# quota filled and every job on it died); 2 keep them near the learner's pace and leave it the node's CPUs.
DMC_MATCHED_STEPS = 13_127
DMC_MATCHED_WORKERS = 2
METHODS["dmc-matched"] = dict(
    desc=f"M8 search-free Deep Monte-Carlo on Fignor and Igor from tier0b-a0, {DMC_MATCHED_STEPS:,} gradient steps (real-v1's "
         "count; run dmc-matched); resumable",
    cpus=32, mem_gb=128, gpu=True, hours=72,
    steps=[[PY, "-m", "ml.selfplay_train", "--run", "dmc-matched", "--config", "tier4_dmc.json", "--mode", "dmc",
            "--init-run", "tier0b-a0",
            "--override", json.dumps({"seed": 1, "selfplay": {"workers": DMC_MATCHED_WORKERS, "games": 20_000_000,
                                                              "max_steps": DMC_MATCHED_STEPS, **_LEARNER}}),
            "--port", "{port}"],
           [PY, "-m", "tools.monitor", "dmc-matched"]])
DMC_ALL = [*DMC_RUNS, "dmc-matched"]
# Seed replicates of the headline agent: real-v1's recipe exactly (from m11-v1's best, the real decks' train split,
# 50k games), seeds 1 and 2 (real-v1 is seed 0). Their spread is the run-to-run noise behind every training comparison.
REAL_SEEDS = (1, 2)
for _seed in REAL_SEEDS:
    METHODS[f"real-v1-s{_seed}"] = dict(
        desc=f"seed replicate of real-v1: seed {_seed}, 50k games on the real train split from m11-v1's best (run real-v1-s{_seed}); resumable",
        cpus=32, mem_gb=128, gpu=True, hours=72,
        steps=[[PY, "-m", "ml.selfplay_train", "--run", f"real-v1-s{_seed}", "--config", "tier2_selfplay_within_turn.json",
                "--init-run", "m11-v1",
                "--override", json.dumps({"seed": _seed, "pool": {"deck_source": "list", "deck_list": "phase3", "split": "train"},
                                          "selfplay": {"workers": 28, "games": 50_000, **_LEARNER}}),
                "--port", "{port}"],
               [PY, "-m", "tools.monitor", f"real-v1-s{_seed}"]])
# The baselines ladders: RandomBot, the search with no network (both regimes), the imitation network alone and with
# search, the DMC agents, and the self-play agents, on Fignor and Igor and on the held-out real decks. Players whose runs
# aren't finished are skipped: run it now for the search-only and RandomBot rows, again after dmc-* and real-v1-s*.
_DMC_PLAYERS = [f"v1:{r}#mode=q" for r in DMC_ALL]
_SEARCH_ONLY = ["search:heuristic", "search:heuristic#regime=full_game", "search:heuristic#regime=full_game,quiet=1"]
ANCHORS_FI = ["heuristic", "random", *_SEARCH_ONLY, "v1:tier0b-a0#search=none", "v1:tier0b-a0", *_DMC_PLAYERS,
              "v1:m9-wt-1", "v1:tier2-v1-s3", _R1]
ANCHORS_REAL = ["heuristic", "random", *_SEARCH_ONLY, "v1:tier0b-a0#search=none", "v1:tier0b-a0", *_DMC_PLAYERS, "v1:m9-wt-1", "v1:tier2-v1-s3", "v1:m11-v1",
                _R1, *[f"v1:real-v1-s{k}" for k in REAL_SEEDS]]
METHODS["eval-paper"] = dict(
    desc="baselines: RandomBot, search with no network, DMC, seed replicates vs the agents, fixed then real test decks "
         "(ladder-anchors-fi, -anchors-real); rerun after dmc-* and real-v1-s* finish (only new pairs are played)",
    cpus=32, mem_gb=64, gpu=True, hours=72, max_w=16,
    steps=[[PY, "-m", "tools.ladder", "--name", "anchors-fi", "--players", *ANCHORS_FI, "--sims", "100", "--seeds", "100",
            "--workers", "{w}", "--skip-missing"],
           [PY, "-m", "tools.ladder", "--name", "anchors-real", "--players", *ANCHORS_REAL, "--sims", "100", "--seeds", "100",
            "--deck-list", "phase3", "--deck-split", "test", "--workers", "{w}", "--skip-missing"]])
# Training curves in Elo: every checkpoint a gate tested (`@g<N>`, the learner at that gate's step) and the warm start
# (`@p0`), each against two anchors only -- HeuristicBot and the run's final network (`--anchors 2`) -- so a curve costs
# two matches a point, not a round robin. m9-wt-1 starts from imitation (the whole climb, fixed decks); real-v1 is the
# headline agent (held-out real decks). Gate numbers past a run's last are skipped.
CURVES = {"m9-wt-1": [], "real-v1": ["--deck-list", "phase3", "--deck-split", "test"]}
CURVE_GATES = 16
METHODS["eval-curves"] = dict(
    desc="training curves: each gate's candidate network of m9-wt-1 (fixed decks) and real-v1 (real test decks) vs "
         "HeuristicBot and the final network (ladder-curve-m9-wt-1, ladder-curve-real-v1)",
    cpus=32, mem_gb=64, gpu=True, hours=72, max_w=16,
    steps=[[PY, "-m", "tools.ladder", "--name", f"curve-{r}", "--anchors", "2",
            "--players", "heuristic", f"v1:{r}@final", f"v1:{r}@p0", *[f"v1:{r}@g{n}" for n in range(1, CURVE_GATES + 1)],
            "--sims", "100", "--seeds", "100", *extra, "--workers", "{w}", "--skip-missing"]
           for r, extra in CURVES.items()])
METHODS["export-paper"] = dict(
    desc="login node: the DMC and seed runs into results/paper, every ladder into results/tables, then the report tables "
         "and tools.paper_stats (then commit and push)",
    local=True,
    steps=[[PY, "-m", "tools.export_results", *DMC_ALL, *[f"real-v1-s{k}" for k in REAL_SEEDS],
            "--out", os.path.join("results", "paper")],
           [PY, "-m", "tools.export_results", "--match", "ladder-", "--out", os.path.join("results", "tables")],
           [PY, "-m", "tools.report_tables", "--results", "results", "--out", os.path.join("results", "tables")],
           [PY, "-m", "tools.paper_stats", "--results", "results", "--out", os.path.join("results", "paper")]])
METHODS["paper-stats"] = dict(
    desc="anywhere, no games: compute used, training curves, losses, hyperparameters, seed spread, bidding intervals and "
         "figures from results/ (results/paper)",
    local=True, steps=[[PY, "-m", "tools.paper_stats", "--results", "results", "--out", os.path.join("results", "paper")]])
# A demo video of the strongest agent's longest turn (2026-12-05): the evaluation files keep only seeds and winners,
# so the games come from self-play shards, which keep every game's choice record and config.
METHODS["demo-turns"] = dict(
    desc="login node: find the longest turns in games real-v1's and m11-v1's best networks played (self-play shards, "
         "read from the end), copy those games into results/demo, then commit and push just that folder",
    local=True, max_w=4,
    steps=[[PY, "-m", "tools.find_long_turns", "--workers", "{w}", "--push"]])
METHODS["smoke-selfplay-v2"] = dict(
    desc="the smoke run with network v2 (O10's A7 inputs): v2 actors, server, learner, gate; minutes (run smoke-sp-v2)",
    cpus=8, mem_gb=32, gpu=True, hours=2,
    steps=[[PY, "-m", "ml.selfplay_train", "--run", "smoke-sp-v2", "--config", "smoke_selfplay_v2.json", "--port", "{port}"],
           [PY, "-m", "tools.monitor", "smoke-sp-v2"]])


# ---------------------------------------------------------------------- config
def settings() -> dict:
    cfg = {}
    path = os.path.join(HERE, "cluster.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    for key, env in (("partition", "KF_PARTITION"), ("cpu_partition", "KF_CPU_PARTITION"), ("account", "KF_ACCOUNT"), ("qos", "KF_QOS"), ("gres", "KF_GRES"), ("gpu_constraint", "KF_GPU_CONSTRAINT"), ("exclude", "KF_EXCLUDE"),
                     ("modules", "KF_MODULES"), ("venv", "KF_VENV"), ("data", "KF_DATA"), ("max_time", "KF_MAX_TIME")):
        if os.environ.get(env):
            cfg[key] = os.environ[env]
    cfg.setdefault("venv", os.path.join(HERE, ".venv-kf"))
    cfg.setdefault("data", os.environ.get("KEYFORGE_DATA")
                   or os.path.join(os.environ.get("SCRATCH", os.path.expanduser("~")), "keyforge-data"))
    cfg.setdefault("logs", os.path.join(cfg["data"], "slurm"))
    return cfg


def venv_python(cfg) -> str:
    for rel in ("bin/python", "Scripts/python.exe"):
        p = os.path.join(cfg["venv"], *rel.split("/"))
        if os.path.exists(p):
            return p
    return sys.executable


def hhmmss(hours: float, cap: str = None) -> str:
    s = int(hours * 3600)
    if cap:
        parts = [int(x) for x in cap.replace("-", ":").split(":")]
        days, rest = (parts[0], parts[1:]) if "-" in cap else (0, parts)
        rest = (rest + [0, 0, 0])[:3] if "-" in cap else ([0] * (3 - len(rest)) + rest)
        s = min(s, days * 86400 + rest[0] * 3600 + rest[1] * 60 + rest[2])
    return f"{s // 86400}-{s % 86400 // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


# --------------------------------------------------------------------- running
def workers(m: dict, cpus: int, mem_gb: float) -> int:
    w = cpus - m.get("reserve", 2)
    w = min(w, m.get("max_w", w), int(mem_gb // m.get("gb_per_w", 1)))
    return max(1, w)


def allocation(m: dict):
    """(cpus, mem_gb) this process may use: the Slurm allocation inside a job, else the machine."""
    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK") or 0)
    if not cpus:
        cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    mem = m.get("mem_gb", 8)
    if not os.environ.get("SLURM_JOB_ID"):
        try:
            mem = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
        except (ValueError, OSError, AttributeError):
            pass
    return cpus, mem


def run_steps(name: str, m: dict, cfg: dict) -> int:
    env = dict(os.environ, KEYFORGE_DATA=cfg["data"], PYTHONUNBUFFERED="1")
    os.makedirs(cfg["data"], exist_ok=True)
    cpus, mem = allocation(m)
    w = workers(m, cpus, mem)
    child = {"p": None}

    def forward(signum, _frame):
        env["KF_TERMINATED"] = "1"
        child["terminated"] = True
        if child["p"] and child["p"].poll() is None:
            child["p"].send_signal(signal.SIGTERM)

    signal.signal(signal.SIGTERM, forward)
    signal.signal(signal.SIGINT, forward)
    py = venv_python(cfg)
    print(f"[run.py] {name}: {cpus} cpus, {mem:.0f} GB, workers={w}, data={cfg['data']}", flush=True)
    for step in m["steps"]:
        port = 20000 + int(os.environ.get("SLURM_JOB_ID") or os.getpid()) % 20000
        argv = [py if a == PY else a.replace("{w}", str(w)).replace("{port}", str(port)) for a in step]
        if argv[1:3] == ["run.py", "--check"] and argv[0] == sys.executable:
            return check()  # already the venv's python (or no venv)
        print(f"[run.py] $ {shlex.join(argv)}", flush=True)
        child["p"] = subprocess.Popen(argv, cwd=HERE, env=env)
        while True:
            try:
                code = child["p"].wait()
                break
            except KeyboardInterrupt:
                pass
        if code != 0:
            return code
    return 0


def check() -> int:
    ok = True
    print("python", sys.version.split()[0])
    try:
        import numpy
        import torch

        print("numpy", numpy.__version__, "| torch", torch.__version__, "| cuda", torch.version.cuda)
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            print(f"gpu: {p.name}, {p.total_memory / 2 ** 30:.0f} GiB, capability {p.major}.{p.minor}, "
                  f"bf16 {torch.cuda.is_bf16_supported()}, devices {torch.cuda.device_count()}")
            x = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
            print("bf16 matmul ok", float((x @ x).float().abs().mean()) > 0)
        else:
            print("NO CUDA: training and the GPU evaluations will not run")
            ok = False
    except Exception as e:  # noqa: BLE001
        print("torch/numpy problem:", e)
        ok = False
    r = subprocess.run([sys.executable, "-m", "tools.compile_engine", "--check"], cwd=HERE)
    print("compiled engine", "up to date" if r.returncode == 0 else "OUT OF DATE: run `python run.py setup`")
    return 0 if ok and r.returncode == 0 else 1


def setup(cfg: dict) -> int:
    venv = cfg["venv"]
    if not os.path.exists(os.path.join(venv, "bin", "python")):
        subprocess.check_call([sys.executable, "-m", "venv", venv])
    py = venv_python(cfg)
    pip = [py, "-m", "pip", "install", "--upgrade", "pip", "numpy"]
    subprocess.check_call(pip)
    torch_cmd = [py, "-m", "pip", "install", "torch"] + (["--index-url", cfg["torch_index"]] if cfg.get("torch_index") else [])
    subprocess.check_call(torch_cmd)
    subprocess.check_call([py, "-m", "tools.compile_engine"], cwd=HERE)
    return subprocess.call([py, "run.py", "--check"], cwd=HERE)


# ------------------------------------------------------------------- slurm side
def sbatch_script(name: str, m: dict, cfg: dict, argv_method: str) -> str:
    lines = ["#!/bin/bash", f"#SBATCH --job-name=kf-{name}", "#SBATCH --nodes=1", "#SBATCH --ntasks=1",
             f"#SBATCH --cpus-per-task={m['cpus']}", f"#SBATCH --mem={int(m['mem_gb'])}G",
             f"#SBATCH --time={hhmmss(m['hours'], cfg.get('max_time'))}",
             f"#SBATCH --output={cfg['logs']}/%x-%j.out", "#SBATCH --no-requeue", "#SBATCH --signal=B:TERM@300"]
    if m.get("gpu"):
        # `gres` (e.g. "gpu:a100:1") only when the site wants it; otherwise --gpus, which a routing
        # submit plugin (BYU's) places on any GPU partition the account may use.
        lines.append(f"#SBATCH --gres={cfg['gres']}" if cfg.get("gres") else f"#SBATCH --gpus={cfg.get('gpus', 1)}")
    if cfg.get("partition") or cfg.get("cpu_partition"):  # CPU-only methods go to cpu_partition when one is set
        lines.append(f"#SBATCH --partition={cfg.get('partition') if m.get('gpu') else cfg.get('cpu_partition') or cfg.get('partition')}")
    if m.get("gpu") and cfg.get("gpu_constraint"):  # node features, e.g. "lovelace|hopper" (a GPU generation)
        lines.append(f"#SBATCH --constraint={cfg['gpu_constraint']}")
    if cfg.get("exclude"):  # nodes to keep off, e.g. one whose GPU has memory (ECC) faults
        lines.append(f"#SBATCH --exclude={cfg['exclude']}")
    for key in ("account", "qos"):
        if cfg.get(key):
            lines.append(f"#SBATCH --{key}={cfg[key]}")
    for mod in str(cfg.get("modules", "")).replace(",", " ").split():
        lines.append(f"module load {mod}")
    # `exec`: --signal=B: signals only the batch shell, which would die of it, with nothing saved
    lines += [f"cd {shlex.quote(HERE)}", "export KF_IN_JOB=1", f"exec python3 run.py {argv_method}"]
    return "\n".join(lines) + "\n"


def submit(name: str, m: dict, cfg: dict, after: list = None) -> str:
    os.makedirs(cfg["logs"], exist_ok=True)
    cmd = ["sbatch", "--parsable"]
    if after:
        cmd.append("--dependency=afterok:" + ":".join(after))
    out = subprocess.run(cmd, input=sbatch_script(name, m, cfg, name), text=True, capture_output=True)
    if out.returncode != 0:
        sys.exit(f"sbatch failed: {out.stderr.strip()}")
    return out.stdout.strip().split(";")[0]


def pause(cfg: dict) -> int:
    out = subprocess.run(["squeue", "-u", os.environ.get("USER", ""), "-h", "-t", "R", "-o", "%i %j"],
                         capture_output=True, text=True).stdout.split("\n")
    for line in filter(None, out):
        jid, jname = line.split(None, 1)
        if jname.startswith("kf-"):
            subprocess.call(["scancel", "--signal=TERM", "--batch", jid])
            print("pausing", jid, jname)
    return 0


def ladder(cfg: dict) -> int:
    data = submit("data", METHODS["data"], cfg)
    rungs = [submit(f"bc-{a}", METHODS[f"bc-{a}"], cfg, [data]) for a in ARCHS]
    probe = submit("probe", METHODS["probe"], cfg, rungs)
    print(f"submitted: data {data} -> {' '.join(rungs)} -> probe {probe}")
    return 0


# ------------------------------------------------------------------------ main
def listing() -> None:
    print(__doc__.split("Keep METHODS")[0].rstrip(), "\n")
    print(f"{'method':<14}{'cpus':>5}{'mem':>6}{'gpu':>5}{'hours':>7}  what")
    for k, m in METHODS.items():
        if m.get("local"):
            print(f"{k:<14}{'-':>5}{'-':>6}{'-':>5}{'-':>7}  {m['desc']}")
        else:
            print(f"{k:<14}{m['cpus']:>5}{m['mem_gb']:>5}G{'1' if m['gpu'] else '0':>5}{m['hours']:>7g}  {m['desc']}")


def main(argv) -> int:
    if len(argv) == 2 and argv[1] == "--check":
        return check()
    if len(argv) != 2 or argv[1] in ("-h", "--help", "list") or argv[1] not in METHODS:
        listing()
        return 0 if len(argv) < 2 or argv[1] in ("-h", "--help", "list") else 2
    name, m, cfg = argv[1], METHODS[argv[1]], settings()
    if name == "setup":
        return setup(cfg)
    if name == "pause":
        return pause(cfg)
    if name == "ladder":
        return ladder(cfg)
    in_job = bool(os.environ.get("KF_IN_JOB"))
    if shutil.which("sbatch") and not in_job and not m.get("local"):
        print(f"submitted batch job {submit(name, m, cfg)} ({name}); log: {cfg['logs']}/kf-{name}-<jobid>.out")
        return 0
    code = run_steps(name, m, cfg)
    if in_job and code == EXIT_PAUSED:
        print(f"[run.py] state saved; python3 run.py {name} resumes it", flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv))
