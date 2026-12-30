"""Particle swarm optimisation that maximises a score over lists of real numbers.

Every particle is one candidate with a position and a velocity. In each iteration:
    velocity = w * velocity                                     keep going the same way
             + c1 * random * (own best position - position)     pull towards its own best
             + c2 * random * (swarm's best position - position) pull towards the swarm's best
    position = position + velocity
A step is limited to a fraction of the allowed range, and particles stop at the edges of the range.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class PSOSettings:
    particles: int = 20
    iterations: int = 40
    w: float = 0.7                   # inertia (momentum)
    c1: float = 1.5                  # trust in the particle's own best
    c2: float = 1.5                  # trust in the swarm's best
    max_step: float = 0.2            # largest step, as a fraction of each number's allowed range

    def __post_init__(self):
        if self.particles < 1 or self.iterations < 1 or self.max_step <= 0:
            raise ValueError("need at least 1 particle, 1 iteration and a positive max_step")


class ParticleSwarm:
    """Call step(score) until done. score gets a list of positions and returns one number for each."""

    def __init__(self, low, high, settings: PSOSettings = PSOSettings(), seed: int = 0, start=None):
        """start: optional known good position, given to the first particle. The others start at random."""
        self.low, self.high = np.array(low, dtype=float), np.array(high, dtype=float)
        if self.low.shape != self.high.shape or np.any(self.high <= self.low):
            raise ValueError("every high limit must be above its low limit")
        self.settings, self.seed = settings, seed
        self.rng = np.random.default_rng(seed)
        shape = (settings.particles, len(self.low))
        self.position = self.rng.uniform(self.low, self.high, shape)
        self.velocity = self.rng.uniform(-self.step_limit, self.step_limit, shape)
        if start is not None:
            start = np.asarray(start, dtype=float)
            if start.shape != self.low.shape or np.any(start < self.low) or np.any(start > self.high):
                raise ValueError("start must lie inside the limits")
            self.position[0] = start
        self.fitness = np.full(settings.particles, -np.inf)              # current scores
        self.own_best = self.position.copy()
        self.own_best_fitness = self.fitness.copy()
        self.iteration = 0           # iterations scored so far

    @property
    def step_limit(self) -> np.ndarray:
        return self.settings.max_step * (self.high - self.low)

    @property
    def progress(self) -> tuple[int, int]:
        """(rounds finished, rounds in total)"""
        return self.iteration, self.settings.iterations

    @property
    def done(self) -> bool:
        return self.iteration >= self.settings.iterations

    @property
    def best(self) -> np.ndarray:
        """The best position any particle has ever visited."""
        return self.own_best[int(np.argmax(self.own_best_fitness))]

    @property
    def best_fitness(self) -> float:
        return float(self.own_best_fitness.max())

    # ---------------------------------------------------------------- main loop
    def move(self) -> None:
        """One velocity and position update for the whole swarm."""
        s = self.settings
        r1, r2 = self.rng.random(self.position.shape), self.rng.random(self.position.shape)
        velocity = (s.w * self.velocity
                    + s.c1 * r1 * (self.own_best - self.position)
                    + s.c2 * r2 * (self.best - self.position))
        velocity = np.clip(velocity, -self.step_limit, self.step_limit)
        target = self.position + velocity
        self.position = np.clip(target, self.low, self.high)
        self.velocity = np.where(self.position == target, velocity, 0.0)      # hit the edge: stop there

    def step(self, score) -> None:
        """Move the swarm (except the first time) and score it."""
        if self.done:
            raise RuntimeError("all iterations are finished")
        if self.iteration > 0:
            self.move()
        fitness = np.asarray(score(list(self.position)), dtype=float)
        if fitness.shape != (len(self.position),) or not np.all(np.isfinite(fitness)):
            raise ValueError("score must return one finite number per particle")
        self.fitness = fitness
        better = fitness > self.own_best_fitness
        self.own_best[better] = self.position[better]
        self.own_best_fitness[better] = fitness[better]
        self.iteration += 1

    # ---------------------------------------------------------------- saving
    ARRAYS = ("low", "high", "position", "velocity", "fitness", "own_best", "own_best_fitness")

    def save(self, path) -> None:
        """Write everything needed to continue. The old file is replaced only when the new one is complete."""
        state = {"settings": asdict(self.settings), "seed": self.seed, "iteration": self.iteration,
                 "rng": self.rng.bit_generator.state, **{k: getattr(self, k).tolist() for k in self.ARRAYS}}
        tmp = Path(path).with_suffix(".tmp")
        tmp.write_text(json.dumps(state))
        os.replace(tmp, path)

    @classmethod
    def load(cls, path) -> ParticleSwarm:
        state = json.loads(Path(path).read_text())
        pso = cls(state["low"], state["high"], PSOSettings(**state["settings"]), state["seed"])
        for k in cls.ARRAYS:
            setattr(pso, k, np.array(state[k]))
        pso.iteration = state["iteration"]
        pso.rng.bit_generator.state = state["rng"]
        return pso
