"""Tiny checks of the GA. The optimiser is tested on a toy sum, never on real training."""
import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from softdrive import training
from softdrive.controllers import NeuralDriver
from softdrive.evaluation import Evaluator
from softdrive.optim import GASettings, GeneticAlgorithm
from softdrive.sim import random_track

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def toy(individuals):
    """Best possible score is 0, when every gene is 0.5."""
    return [-float(np.sum((x - 0.5) ** 2)) for x in individuals]


def train(ga, evaluator, folder):
    return training.train(ga, evaluator, folder, NeuralDriver.from_numbers, "generation")


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_improves_on_a_toy_problem_and_never_loses_the_best():
    ga, best = GeneticAlgorithm(5, seed=0), []
    while not ga.done:
        ga.step(toy)
        best.append(ga.fitness.max())
    assert len(best) == 50 and ga.population.shape == (40, 5)
    assert all(b >= a for a, b in zip(best, best[1:]))
    assert best[-1] > -0.05 and best[-1] > best[0]
    assert toy([ga.best])[0] == best[-1]
    with pytest.raises(RuntimeError):
        ga.step(toy)


def test_only_children_are_scored_and_elites_are_unchanged():
    ga, sizes = GeneticAlgorithm(4, seed=1), []

    def score(individuals):
        sizes.append(len(individuals))
        return toy(individuals)

    ga.step(score)
    top2 = ga.population[np.argsort(-ga.fitness)[:2]].copy()
    ga.step(score)
    assert sizes == [40, 38]
    assert np.array_equal(ga.population[:2], top2)


def test_mutation_shrinks_from_start_to_end():
    ga, sigmas = GeneticAlgorithm(3), []
    ga.step(toy)
    while not ga.done:
        sigmas.append(ga.sigma)
        ga.step(toy)
    assert sigmas[0] == pytest.approx(0.5) and sigmas[-1] == pytest.approx(0.1)
    assert all(b < a for a, b in zip(sigmas, sigmas[1:]))


def test_operators():
    ga = GeneticAlgorithm(10_000, GASettings(population=6), seed=2)
    a, b = np.zeros(10_000), np.ones(10_000)
    assert ga.crossover(a, b).mean() == pytest.approx(0.5, abs=0.03)
    change = ga.mutate(a, 0.5)
    assert np.mean(change != 0) == pytest.approx(0.1, abs=0.02)
    assert change[change != 0].std() == pytest.approx(0.5, abs=0.05)
    ga.fitness = np.arange(6.0)
    worst_two = ga.population[:2]
    for _ in range(50):                       # a tournament of 3 can never be won by the two worst
        parent = ga.select()
        assert not any(np.array_equal(parent, w) for w in worst_two)


def test_resume_gives_exactly_the_same_result(tmp_path):
    settings = GASettings(population=8, generations=6)
    full = GeneticAlgorithm(4, settings, seed=3)
    while not full.done:
        full.step(toy)
    part = GeneticAlgorithm(4, settings, seed=3)
    for _ in range(3):
        part.step(toy)
    part.save(tmp_path / "s.json")
    part = GeneticAlgorithm.load(tmp_path / "s.json")
    while not part.done:
        part.step(toy)
    assert np.array_equal(part.population, full.population) and np.array_equal(part.fitness, full.fitness)


def test_bad_settings_and_scores_rejected():
    with pytest.raises(ValueError):
        GASettings(population=2, elite=2)
    with pytest.raises(ValueError):
        GeneticAlgorithm(3).step(lambda xs: [float("nan")] * len(xs))


def test_training_loop_saves_and_resumes(tmp_path):
    """4 networks, 1 easy track: checks the files, not the driving."""
    folder, settings = tmp_path / "run", GASettings(population=4, generations=3)
    with Evaluator([random_track(0, "easy")], workers=1) as ev:
        ga = GeneticAlgorithm(90, settings, seed=0)
        full = train(ga, ev, tmp_path / "full")

        half = GeneticAlgorithm(90, settings, seed=0)
        real_step, calls = half.step, []

        def step(score):
            if len(calls) == 2:
                raise KeyboardInterrupt
            calls.append(1)
            real_step(score)

        half.step = step
        with pytest.raises(KeyboardInterrupt):
            train(half, ev, folder)
        train(GeneticAlgorithm.load(folder / "state.json"), ev, folder)
        expected = ev.score([full])[0].fitness

    with open(folder / "log.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["generation"] for r in rows] == ["1", "2", "3"]
    assert float(rows[-1]["best_fitness"]) == pytest.approx(expected, abs=1e-4)
    assert np.array_equal(NeuralDriver.load(folder / "best.json").weights, full.weights)

    load_script("plot_training").plot({"run": folder / "log.csv"}, tmp_path / "curve.png")
    assert (tmp_path / "curve.png").stat().st_size > 5000
