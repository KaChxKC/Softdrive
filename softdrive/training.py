"""Training runs shared by the GA and the PSO: the loop, its files, and loading the trained drivers.

A run is a folder results/<ga or pso>/<name>/ with
    best.json    the best driver so far
    log.csv      scores after every round (generation or iteration)
    state.json   everything needed to resume
"""
from __future__ import annotations

import csv
import time
from pathlib import Path

from .controllers import HybridDriver, NeuralDriver
from .evaluation import Evaluator, get_set

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
TRAINED = {"neural": ("ga", NeuralDriver), "hybrid": ("pso", HybridDriver)}      # driver -> results folder, class
DETAILS = ("laps", "crash_rate", "stall_rate", "speed")


def load_trained(kind: str, run: str | None = None):
    """The best driver of one run, or of the newest run (None if nothing is trained yet)."""
    folder, cls = TRAINED[kind]
    folder = RESULTS_DIR / folder
    if run and not (folder / run / "best.json").exists():
        raise SystemExit(f"no trained {kind} driver in {folder / run}")
    found = [folder / run / "best.json"] if run else sorted(folder.glob("*/best.json"), key=lambda p: p.stat().st_mtime)
    if not found:
        return None
    print(f"{kind} driver: {found[-1]}")
    return cls.load(found[-1])


def _read_log(path: Path, up_to: int) -> list[dict]:
    """Rows of the rounds that the saved state already contains (the first column is the round)."""
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return [row for row in csv.DictReader(f) if int(next(iter(row.values()))) <= up_to]


def train(optimiser, evaluator: Evaluator, folder: Path, make_driver, round_name: str):
    """Run the remaining rounds, saving after each one. Returns the best driver.

    optimiser: GeneticAlgorithm or ParticleSwarm. make_driver turns its list of numbers into a driver.
    """
    folder.mkdir(parents=True, exist_ok=True)
    done, total = optimiser.progress
    rows = _read_log(folder / "log.csv", done)
    best = {"fitness": optimiser.best_fitness}                   # exact, the log is rounded
    if rows:
        best.update({k: float(rows[-1][f"best_{k}"]) for k in DETAILS})

    def score(candidates):
        scores = evaluator.score([make_driver(c) for c in candidates])
        top = max(scores, key=lambda s: s.fitness)
        if top.fitness > best["fitness"]:
            best.update(fitness=top.fitness, laps=top.laps, crash_rate=top.crash_rate,
                        stall_rate=top.stall_rate, speed=top.mean_speed)
        return [s.fitness for s in scores]

    while not optimiser.done:
        start = time.perf_counter()
        optimiser.step(score)
        seconds = time.perf_counter() - start
        done, mean = optimiser.progress[0], float(optimiser.fitness.mean())
        rows.append({round_name: done, "best_fitness": round(best["fitness"], 4), "mean_fitness": round(mean, 4),
                     **{f"best_{k}": round(best[k], 4) for k in DETAILS}, "seconds": round(seconds, 1)})
        make_driver(optimiser.best).save(folder / "best.json", **{round_name: done}, seed=optimiser.seed, train=best)
        with open(folder / "log.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        optimiser.save(folder / "state.json")
        print(f"{round_name} {done:3d}/{total}  best {best['fitness']:6.3f}  mean {mean:6.3f}  |  "
              f"best driver: laps {best['laps']:.2f}  crash {best['crash_rate']:4.0%}  stall {best['stall_rate']:4.0%}  "
              f"{best['speed']:4.1f} m/s  |  {seconds:5.1f} s, about {seconds * (total - done) / 60:.1f} min left",
              flush=True)
    return make_driver(optimiser.best)


def run_training(new, load, kind: str, name: str, resume: bool, workers: int, round_name: str, script: str):
    """What the training scripts do after reading their options. new() and load(path) return the optimiser."""
    subfolder, cls = TRAINED[kind]
    folder = RESULTS_DIR / subfolder / name
    state = folder / "state.json"
    if resume:
        if not state.exists():
            raise SystemExit(f"nothing to resume in {folder}")
        optimiser = load(state)
    elif state.exists():
        raise SystemExit(f"{folder} already has a run. Add --resume to continue it, or pick another --name.")
    else:
        optimiser = new()

    tracks = get_set("train")
    make_driver = cls.from_numbers
    print(f"run '{name}': seed {optimiser.seed}, {len(optimiser.fitness)} drivers, {optimiser.progress[1]} "
          f"{round_name}s, {len(tracks)} training tracks, {workers} workers (Ctrl+C to stop)", flush=True)
    try:
        with Evaluator(tracks, workers) as evaluator:
            driver = train(optimiser, evaluator, folder, make_driver, round_name)
    except KeyboardInterrupt:
        hint = f"continue with: python scripts/{script} --name {name} --resume" if state.exists() else "nothing saved yet"
        raise SystemExit(f"\nstopped after {round_name} {optimiser.progress[0]} - {hint}")
    print(f"done, saved in {folder}")
    return driver
