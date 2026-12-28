"""Train the neural driver with the genetic algorithm. Results go to results/ga/<name>/

Run from program_files:
    python scripts/train_ga.py --name trial --generations 10      # short trial run
    python scripts/train_ga.py --seed 0                           # full run: 40 networks, 50 generations -> seed0
    python scripts/train_ga.py --name seed0 --resume              # continue a stopped run

Ctrl+C stops safely: every finished generation is already saved.
Files: best.json (best network so far), log.csv (scores per generation), state.json (for --resume)
"""
import argparse
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from softdrive.controllers import NeuralDriver
from softdrive.controllers.neural import N_WEIGHTS
from softdrive.evaluation import Evaluator, get_set
from softdrive.evaluation.settings import WORKERS
from softdrive.optim import GASettings, GeneticAlgorithm

RUNS_DIR = ROOT / "results" / "ga"
COLUMNS = ["generation", "best_fitness", "mean_fitness", "best_laps", "best_crash_rate", "best_stall_rate",
           "best_speed", "seconds"]


def read_log(path: Path, up_to: int) -> list[dict]:
    """Rows of the generations that the saved state already contains."""
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return [row for row in csv.DictReader(f) if int(row["generation"]) <= up_to]


def write_log(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def train(ga: GeneticAlgorithm, evaluator: Evaluator, folder: Path) -> NeuralDriver:
    """Run the remaining generations, saving after each one. Returns the best driver."""
    folder.mkdir(parents=True, exist_ok=True)
    rows = read_log(folder / "log.csv", ga.generation)
    best = {"fitness": float(ga.fitness.max())}
    if rows:
        best = {k: float(rows[-1][f"best_{k}"]) for k in ("laps", "crash_rate", "stall_rate", "speed")}
        best["fitness"] = float(ga.fitness.max())            # exact, the log is rounded

    def score(individuals):
        scores = evaluator.score([NeuralDriver(w) for w in individuals])
        top = max(scores, key=lambda s: s.fitness)
        if top.fitness > best["fitness"]:
            best.update(fitness=top.fitness, laps=top.laps, crash_rate=top.crash_rate,
                        stall_rate=top.stall_rate, speed=top.mean_speed)
        return [s.fitness for s in scores]

    total = ga.settings.generations
    while not ga.done:
        start = time.perf_counter()
        ga.step(score)
        seconds = time.perf_counter() - start
        rows.append({"generation": ga.generation, "mean_fitness": round(float(ga.fitness.mean()), 4),
                     **{f"best_{k}": round(v, 4) for k, v in best.items()}, "seconds": round(seconds, 1)})
        NeuralDriver(ga.best).save(folder / "best.json", generation=ga.generation, seed=ga.seed, train=best)
        write_log(folder / "log.csv", rows)
        ga.save(folder / "state.json")
        print(f"gen {ga.generation:3d}/{total}  best {best['fitness']:6.3f}  mean {ga.fitness.mean():6.3f}  |  "
              f"best driver: laps {best['laps']:.2f}  crash {best['crash_rate']:4.0%}  stall {best['stall_rate']:4.0%}  "
              f"{best['speed']:4.1f} m/s  |  {seconds:5.1f} s, about {seconds * (total - ga.generation) / 60:.1f} min left",
              flush=True)
    return NeuralDriver(ga.best)


def main():
    d = GASettings()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0, help="random seed of the run (default 0)")
    parser.add_argument("--generations", type=int, default=d.generations)
    parser.add_argument("--population", type=int, default=d.population)
    parser.add_argument("--workers", type=int, default=WORKERS, help="CPU processes used for scoring")
    parser.add_argument("--name", help="folder name in results/ga (default: seed<seed>)")
    parser.add_argument("--resume", action="store_true", help="continue a stopped run with its own settings")
    args = parser.parse_args()

    name = args.name or f"seed{args.seed}"
    folder = RUNS_DIR / name
    state = folder / "state.json"
    if args.resume:
        if not state.exists():
            raise SystemExit(f"nothing to resume in {folder}")
        ga = GeneticAlgorithm.load(state)
    elif state.exists():
        raise SystemExit(f"{folder} already has a run. Add --resume to continue it, or pick another --name.")
    else:
        ga = GeneticAlgorithm(N_WEIGHTS, GASettings(population=args.population, generations=args.generations), args.seed)

    tracks = get_set("train")
    print(f"run '{name}': seed {ga.seed}, {ga.settings.population} networks, {ga.settings.generations} generations, "
          f"{len(tracks)} training tracks, {args.workers} workers (Ctrl+C to stop)", flush=True)
    try:
        with Evaluator(tracks, args.workers) as evaluator:
            train(ga, evaluator, folder)
    except KeyboardInterrupt:
        hint = f"continue with: python scripts/train_ga.py --name {name} --resume" if state.exists() else "nothing saved yet"
        raise SystemExit(f"\nstopped after generation {ga.generation} - {hint}")
    print(f"done, saved in {folder}\nwatch it: python scripts/view.py --driver neural --run {name} --set train")


if __name__ == "__main__":
    main()
