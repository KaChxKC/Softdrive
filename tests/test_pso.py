"""Tiny checks of the PSO. The optimiser is tested on a toy sum, never on real training."""
import csv

import numpy as np
import pytest

from softdrive import training
from softdrive.controllers import HybridDriver
from softdrive.controllers.hybrid import HAND_SET, HIGH, LOW
from softdrive.evaluation import Evaluator
from softdrive.optim import ParticleSwarm, PSOSettings
from softdrive.sim import random_track

BOX = (np.zeros(5), np.full(5, 10.0))


def toy(positions):
    """Best possible score is 0, when every number is 7."""
    return [-float(np.sum((x - 7) ** 2)) for x in positions]


def test_improves_on_a_toy_problem_and_never_loses_the_best():
    pso, best = ParticleSwarm(*BOX, seed=0), []
    while not pso.done:
        pso.step(toy)
        best.append(pso.best_fitness)
        assert np.all((pso.position >= 0) & (pso.position <= 10))
    assert len(best) == 40 and all(b >= a for a, b in zip(best, best[1:]))
    assert best[-1] > -0.05 and toy([pso.best])[0] == best[-1]
    with pytest.raises(RuntimeError):
        pso.step(toy)


class HalfRandom:
    """Stands in for the random generator so a step can be worked out by hand."""
    def __init__(self, *values):
        self.values = list(values)

    def random(self, shape):
        return np.full(shape, self.values.pop(0))


def test_one_hand_worked_move():
    """The 'fast' example: at 14, moving +1, own best 16, swarm best 18, allowed 7 to 21."""
    pso = ParticleSwarm([7.0], [21.0], PSOSettings(particles=2))
    pso.position, pso.velocity = np.array([[14.0], [18.0]]), np.array([[1.0], [0.0]])
    pso.own_best, pso.own_best_fitness = np.array([[16.0], [18.0]]), np.array([1.0, 2.0])
    pso.rng = HalfRandom(0.5, 0.4)
    pso.move()                                          # 0.7 + 1.5 + 2.4 = 4.6, limited to 20% of 14 = 2.8
    assert pso.position[0, 0] == pytest.approx(16.8)
    assert pso.position[1, 0] == pytest.approx(18.0)    # already at both bests and not moving

    pso = ParticleSwarm([7.0], [21.0], PSOSettings(particles=2, max_step=1.0))
    pso.position, pso.velocity = np.array([[14.0], [18.0]]), np.array([[1.0], [0.0]])
    pso.own_best, pso.own_best_fitness = np.array([[16.0], [18.0]]), np.array([1.0, 2.0])
    pso.rng = HalfRandom(0.5, 0.4)
    pso.move()
    assert pso.position[0, 0] == pytest.approx(18.6)


def test_particles_stop_at_the_edge():
    pso = ParticleSwarm([0.0], [10.0], PSOSettings(particles=1))
    pso.position, pso.velocity = np.array([[9.5]]), np.array([[2.0]])
    pso.own_best, pso.own_best_fitness = np.array([[9.5]]), np.array([1.0])
    pso.move()
    assert pso.position[0, 0] == 10.0 and pso.velocity[0, 0] == 0.0


def test_first_particle_gets_the_known_start():
    start = np.full(5, 3.0)
    pso = ParticleSwarm(*BOX, seed=1, start=start)
    assert np.array_equal(pso.position[0], start) and not np.any(np.all(pso.position[1:] == start, axis=1))
    pso.step(toy)
    assert pso.best_fitness >= toy([start])[0]
    with pytest.raises(ValueError):
        ParticleSwarm(*BOX, start=np.full(5, 11.0))
    with pytest.raises(ValueError):
        ParticleSwarm([1.0], [1.0])


def test_resume_gives_exactly_the_same_result(tmp_path):
    settings = PSOSettings(particles=6, iterations=8)
    full = ParticleSwarm(*BOX, settings, seed=3)
    while not full.done:
        full.step(toy)
    part = ParticleSwarm(*BOX, settings, seed=3)
    for _ in range(4):
        part.step(toy)
    part.save(tmp_path / "s.json")
    part = ParticleSwarm.load(tmp_path / "s.json")
    while not part.done:
        part.step(toy)
    assert np.array_equal(part.position, full.position) and np.array_equal(part.best, full.best)


def test_training_loop_with_the_hybrid(tmp_path):
    """2 particles, 2 iterations, 1 easy track: checks the files, not the driving."""
    pso = ParticleSwarm(LOW, HIGH, PSOSettings(particles=2, iterations=2), seed=0, start=HAND_SET)
    with Evaluator([random_track(8, "easy")], workers=1) as ev:
        driver = training.train(pso, ev, tmp_path, HybridDriver.from_numbers, "iteration")
        fitness = ev.score([driver])[0].fitness
    with open(tmp_path / "log.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["iteration"] for r in rows] == ["1", "2"]
    assert float(rows[-1]["best_fitness"]) == pytest.approx(fitness, abs=1e-4)
    assert HybridDriver.load(tmp_path / "best.json").breakpoints == driver.breakpoints


def test_newest_run_is_loaded(tmp_path, monkeypatch):
    monkeypatch.setattr(training, "RESULTS_DIR", tmp_path)
    assert training.load_trained("hybrid") is None
    (tmp_path / "pso" / "a").mkdir(parents=True)
    HybridDriver.from_numbers(HAND_SET).save(tmp_path / "pso" / "a" / "best.json")
    assert isinstance(training.load_trained("hybrid"), HybridDriver)
    with pytest.raises(SystemExit):
        training.load_trained("hybrid", "missing")
