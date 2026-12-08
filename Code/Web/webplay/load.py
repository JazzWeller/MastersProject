"""How many people may play at once.

Three loads are watched for the whole PC: processor, graphics card, memory (each 0-100%). Each game's own cost is
measured too, per kind of bot. A new game starts only if every load, plus what that game is expected to add, stays at
or under its limit (processor and graphics card: the target, 60%; memory: 60%). So the limit n moves with the bots in play
and with whatever else the PC is doing. Running games are never stopped, so other programs can push the PC past it.

A bot's cost starts at a cautious guess (a bot thinking nonstop, measured on this PC) and moves to the measured
average as games are played.
"""

from __future__ import annotations

import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, Optional

import psutil

RESOURCES = ("cpu", "gpu", "ram")
TARGET = 60.0
RAM_LIMIT = 60.0  # the whole PC's memory, other programs included
MIN_SEATS = 5  # games that may always run, however busy the PC is (user decision 2026-12-08)
WINDOW = 60.0  # seconds the PC's load is averaged over
WARMUP = 60.0  # a new game is charged in full until it has had time to show in that average
# Nonstop-thinking cost of one game, % of this PC: 18 such games used 55% processor and 9% graphics (2026-12-02).
NONSTOP = {"random": (0.5, 0.0), "heuristic": (0.5, 0.0), "policy": (1.5, 0.5), "search": (3.1, 1.0)}
PRIOR_SECONDS = 600.0  # the guess counts as this much measured play
CPU_OVERHEAD = 1.35  # whole-PC processor use per unit seen in our own processes (checked by webtools/loadtest.py)


class GpuMeter:
    """One long-running nvidia-smi, sampled every 2 s (0 if there's no NVIDIA card)."""

    def __init__(self):
        self.value = 0.0
        self._proc: Optional[subprocess.Popen] = None
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            self._proc = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits", "-lms", "2000"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            for line in self._proc.stdout:
                try:
                    self.value = float(line.strip())
                except ValueError:
                    pass
        except OSError:
            pass

    def close(self):
        if self._proc is not None:
            self._proc.kill()


@dataclass
class Cost:
    cpu: float
    gpu: float
    ram: float
    seconds: float = PRIOR_SECONDS

    def add(self, seconds: float, cpu: float, gpu: float, ram: float) -> None:
        """`cpu`, `gpu`: average % over `seconds` of play. Old play fades out over about 2 hours of games."""
        self.seconds = min(self.seconds, 7200.0)
        w = seconds / (self.seconds + seconds)
        self.cpu += w * (cpu - self.cpu)
        self.gpu += w * (gpu - self.gpu)
        self.ram += w * (ram - self.ram)
        self.seconds += seconds


@dataclass
class LiveGame:
    kind: str
    started: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)
    cpu_seconds: float = 0.0
    evals: int = 0


class LoadMonitor:
    def __init__(self, target: float = TARGET, gpu: Optional[GpuMeter] = None, clock=time.time):
        self.target, self.gpu, self.clock = target, gpu, clock
        self.limits = {"cpu": target, "gpu": target, "ram": RAM_LIMIT}
        self.samples: deque = deque()
        self.games: Dict[str, LiveGame] = {}
        self.ended: deque = deque()  # (when, kind, share of the window it was running)
        ram = 100 * 60e6 / psutil.virtual_memory().total
        self._ram = ram
        self.costs: Dict[str, Cost] = {}
        self.net_cpu_rate = 0.0  # network server: processor seconds per evaluated position (set by NetServer reports)
        self.net_gpu_rate = 0.0  # and graphics seconds per position
        psutil.cpu_percent(None)

    # ----------------------------------------------------- whole PC ----
    def sample(self) -> None:
        self.record(psutil.cpu_percent(None), self.gpu.value if self.gpu else 0.0, psutil.virtual_memory().percent)

    def record(self, cpu: float, gpu: float, ram: float) -> None:
        now = self.clock()
        self.samples.append((now, (cpu, gpu, ram)))
        while self.samples and self.samples[0][0] < now - WINDOW:
            self.samples.popleft()

    def load(self) -> Dict[str, float]:
        if not self.samples:
            return dict.fromkeys(RESOURCES, 0.0)
        out = {r: sum(s[1][i] for s in self.samples) / len(self.samples) for i, r in enumerate(RESOURCES)}
        out["ram"] = self.samples[-1][1][2]  # memory doesn't spike; the newest value is the right one
        return out

    # ------------------------------------------------------ per game ----
    def cost(self, spec) -> Cost:
        c = self.costs.get(spec.key)
        if c is None:
            cpu, gpu = NONSTOP[spec.kind]
            c = self.costs[spec.key] = Cost(cpu, gpu, self._ram)
        return c

    def game_started(self, gid: str, spec) -> None:
        now = self.clock()
        self.games[gid] = LiveGame(spec.key, now, now)
        self.cost(spec)

    def game_report(self, gid: str, cpu_seconds: float, evals: int, rss: float) -> None:
        """Running totals from a game's own process."""
        g = self.games.get(gid)
        if g is None:
            return
        now = self.clock()
        dt = now - g.last_seen
        if dt < 5:
            return
        dcpu, dev = cpu_seconds - g.cpu_seconds, evals - g.evals
        g.cpu_seconds, g.evals, g.last_seen = cpu_seconds, evals, now
        cores = psutil.cpu_count()
        cpu = 100 * CPU_OVERHEAD * (dcpu + dev * self.net_cpu_rate) / dt / cores
        gpu = 100 * dev * self.net_gpu_rate / dt
        self.costs[g.kind].add(dt, cpu, gpu, 100 * rss / psutil.virtual_memory().total)

    def game_ended(self, gid: str) -> None:
        g = self.games.pop(gid, None)
        if g is not None:
            now = self.clock()
            self.ended.append((now, g.kind, min(1.0, (now - g.started) / WINDOW)))

    # ----------------------------------------------------- admission ----
    def _just_started(self, now: float, r: str) -> float:
        """What games under WARMUP old already add to the newest readings (they're charged separately)."""
        return sum(max(0.0, 1 - (now - g.started) / WARMUP) * getattr(self.costs[g.kind], r) for g in self.games.values())

    def projected(self) -> Dict[str, float]:
        """The load once the newest games' costs are fully in the average and the ended games' are out of it.
        Never below the last 10 seconds' actual processor and graphics load."""
        out, now = self.load(), self.clock()
        while self.ended and now - self.ended[0][0] > WINDOW:
            self.ended.popleft()
        for when, kind, share in self.ended:
            for r in ("cpu", "gpu"):  # (memory is the newest value: an ended game is already out of it)
                out[r] -= share * (1 - (now - when) / WINDOW) * getattr(self.costs[kind], r)
        recent = [s for s in self.samples if s[0] > now - 10] or [(now, (0.0, 0.0, 0.0))]
        for i, r in enumerate(("cpu", "gpu")):
            out[r] = max(out[r], sum(s[1][i] for s in recent) / len(recent) - self._just_started(now, r))
        for g in self.games.values():
            missing = max(0.0, 1 - (now - g.started) / WARMUP)
            c = self.costs[g.kind]
            for r in RESOURCES:
                out[r] += missing * getattr(c, r)
        return out

    def room_for(self, spec) -> int:
        """How many more games against this bot fit under the target, and never fewer than fill MIN_SEATS."""
        p, c = self.projected(), self.cost(spec)
        fits = int(min((self.limits[r] - p[r]) / max(getattr(c, r), 1e-3) for r in RESOURCES))
        return max(0, fits, MIN_SEATS - len(self.games))

    def status(self, spec) -> dict:
        return {"playing": len(self.games), "limit": len(self.games) + min(self.room_for(spec), 500),
                "load": {r: round(v) for r, v in self.load().items()}, "target": self.target}
