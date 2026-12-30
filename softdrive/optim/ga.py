"""Genetic algorithm that maximises a score over lists of real numbers (genes).

Generation 1 is random. Every later generation is made of:
    the best `elite` individuals, copied unchanged
    children: two parents picked by tournament -> uniform crossover -> Gaussian mutation
The mutation size shrinks in a straight line from sigma_start to sigma_end.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class GASettings:
    population: int = 40
    generations: int = 50
    tournament: int = 3
    elite: int = 2
    mutation_rate: float = 0.1       # chance that one gene is changed
    sigma_start: float = 0.5         # typical size of a change in the first children
    sigma_end: float = 0.1           # ... and in the last generation
    init_sigma: float = 1.0          # spread of the random first generation

    def __post_init__(self):
        if not 0 <= self.elite < self.population:
            raise ValueError("elite must be smaller than the population")
        if self.generations < 1 or not 1 <= self.tournament <= self.population:
            raise ValueError("need at least 1 generation and 1 <= tournament <= population")


class GeneticAlgorithm:
    """Call step(score) until done. score gets a list of individuals and returns one number for each."""

    def __init__(self, n_genes: int, settings: GASettings = GASettings(), seed: int = 0):
        self.settings, self.seed = settings, seed
        self.rng = np.random.default_rng(seed)
        self.population = self.rng.normal(0.0, settings.init_sigma, (settings.population, n_genes))
        self.fitness = np.full(settings.population, -np.inf)
        self.generation = 0          # generations scored so far

    @property
    def done(self) -> bool:
        return self.generation >= self.settings.generations

    @property
    def best(self) -> np.ndarray:
        return self.population[int(np.argmax(self.fitness))]

    @property
    def best_fitness(self) -> float:
        return float(self.fitness.max())

    @property
    def progress(self) -> tuple[int, int]:
        """(rounds finished, rounds in total)"""
        return self.generation, self.settings.generations

    @property
    def sigma(self) -> float:
        """Mutation size for the children of the next generation."""
        s = self.settings
        t = (self.generation - 1) / max(s.generations - 2, 1)
        return s.sigma_start + (s.sigma_end - s.sigma_start) * min(max(t, 0.0), 1.0)

    # ---------------------------------------------------------------- operators
    def select(self) -> np.ndarray:
        """Tournament: draw a few individuals at random, the fittest becomes a parent."""
        drawn = self.rng.choice(len(self.population), self.settings.tournament, replace=False)
        return self.population[drawn[np.argmax(self.fitness[drawn])]]

    def crossover(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Uniform: every gene comes from either parent with equal chance."""
        return np.where(self.rng.random(len(a)) < 0.5, a, b)

    def mutate(self, genes: np.ndarray, sigma: float) -> np.ndarray:
        hit = self.rng.random(len(genes)) < self.settings.mutation_rate
        return genes + hit * self.rng.normal(0.0, sigma, len(genes))

    # ---------------------------------------------------------------- main loop
    def step(self, score) -> None:
        """Make and score one generation."""
        if self.done:
            raise RuntimeError("all generations are finished")
        if self.generation == 0:
            self.fitness = self._score(score, self.population)
        else:
            s, sigma = self.settings, self.sigma
            elite = np.argsort(-self.fitness, kind="stable")[:s.elite]
            children = np.array([self.mutate(self.crossover(self.select(), self.select()), sigma)
                                 for _ in range(s.population - s.elite)])
            scores = self._score(score, children)                # elites keep their known score
            self.fitness = np.concatenate([self.fitness[elite], scores])
            self.population = np.concatenate([self.population[elite], children])
        self.generation += 1

    @staticmethod
    def _score(score, individuals) -> np.ndarray:
        out = np.asarray(score(list(individuals)), dtype=float)
        if out.shape != (len(individuals),) or not np.all(np.isfinite(out)):
            raise ValueError("score must return one finite number per individual")
        return out

    # ---------------------------------------------------------------- saving
    def save(self, path) -> None:
        """Write everything needed to continue. The old file is replaced only when the new one is complete."""
        state = {"settings": asdict(self.settings), "seed": self.seed, "generation": self.generation,
                 "rng": self.rng.bit_generator.state, "fitness": self.fitness.tolist(),
                 "population": self.population.tolist()}
        tmp = Path(path).with_suffix(".tmp")
        tmp.write_text(json.dumps(state))
        os.replace(tmp, path)

    @classmethod
    def load(cls, path) -> GeneticAlgorithm:
        state = json.loads(Path(path).read_text())
        population = np.array(state["population"])
        ga = cls(population.shape[1], GASettings(**state["settings"]), state["seed"])
        ga.population, ga.fitness = population, np.array(state["fitness"])
        ga.generation = state["generation"]
        ga.rng.bit_generator.state = state["rng"]
        return ga
