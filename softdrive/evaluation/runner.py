"""Run drivers on tracks and score them, one by one or in parallel on several CPU cores.

Parallel use on Windows needs the usual guard in scripts:

    if __name__ == "__main__":
        with Evaluator(get_set("train")) as ev:
            scores = ev.score(drivers)
"""
from __future__ import annotations

import signal
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from ..sim import DrivingEnv
from .fitness import track_fitness
from .settings import WORKERS


@dataclass
class RunResult:
    track: str
    lap_fraction: float      # laps completed (can be below 0 if driven backwards)
    crashed: bool
    stalled: bool            # stopped making progress
    finished: bool
    mean_speed: float        # m/s
    time: float              # simulated seconds
    fitness: float


@dataclass
class Score:
    fitness: float           # mean fitness over the tracks
    laps: float              # mean laps completed (clipped to 0..1 per track)
    crash_rate: float        # fraction of tracks where the car crashed
    stall_rate: float        # fraction of tracks where the car stopped making progress
    mean_speed: float        # mean of the per-track average speeds (m/s)
    runs: list = field(default_factory=list)


def run_episode(driver, track, laps: int = 1) -> RunResult:
    env = DrivingEnv(track, laps=laps)
    obs = env.reset()
    driver.reset()
    while not env.done:
        obs, _ = env.step(*driver.act(obs))
    return RunResult(track.name, env.lap_fraction, env.crashed, env.stalled, env.finished, env.mean_speed,
                     env.steps * env.dt, track_fitness(env.lap_fraction / laps, env.mean_speed,
                                                       env.crashed, env.stalled))


def evaluate(driver, tracks) -> Score:
    """Score one driver on a list of tracks."""
    runs = [run_episode(driver, t) for t in tracks]
    return Score(
        fitness=float(np.mean([r.fitness for r in runs])),
        laps=float(np.mean([min(max(r.lap_fraction, 0.0), 1.0) for r in runs])),
        crash_rate=float(np.mean([r.crashed for r in runs])),
        stall_rate=float(np.mean([r.stalled for r in runs])),
        mean_speed=float(np.mean([r.mean_speed for r in runs])),
        runs=runs,
    )


# ---------------------------------------------------------------- parallel
_TRACKS = None


def _init_worker(tracks) -> None:
    global _TRACKS
    signal.signal(signal.SIGINT, signal.SIG_IGN)      # Ctrl+C is handled by the main process
    _TRACKS = tracks


def _evaluate_in_worker(driver) -> Score:
    return evaluate(driver, _TRACKS)


class Evaluator:
    """Scores many drivers on a fixed set of tracks.

    workers > 1 keeps a pool of worker processes alive between calls, so a
    GA can score every generation without restarting them. workers = 1 runs
    everything in this process.
    """

    def __init__(self, tracks, workers: int = WORKERS):
        self.tracks = tuple(tracks)
        self.workers = workers
        self._pool = None
        if workers > 1:
            self._pool = ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(self.tracks,))

    def score(self, drivers) -> list[Score]:
        drivers = list(drivers)
        if self._pool is None:
            return [evaluate(d, self.tracks) for d in drivers]
        return list(self._pool.map(_evaluate_in_worker, drivers))

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(cancel_futures=True)
            self._pool = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
